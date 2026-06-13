from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, ClassVar

from .base import BaseSource, register_source


REMOVED_MARKERS = {"[removed]", "[deleted]"}
DEFAULT_LISTINGS = [
    ("top", {"time_filter": "all", "limit": 1000}),
    ("top", {"time_filter": "year", "limit": 1000}),
    ("top", {"time_filter": "month", "limit": 1000}),
    ("hot", {"limit": 1000}),
]


@register_source
@dataclass
class RedditSource(BaseSource):
    name: ClassVar[str] = "reddit"

    subreddit: str
    min_body_length: int = 50
    min_item_score: int = 25
    min_support_score: int = 10
    min_support_length: int = 30

    @classmethod
    def add_arguments(cls, parser) -> None:
        parser.add_argument("--dataset", required=True, help="Dataset slug for output files.")
        parser.add_argument("--subreddit", required=True, help="Subreddit name without the r/ prefix.")
        parser.add_argument("--min-body-length", type=int, default=50)
        parser.add_argument("--min-item-score", type=int, default=25)
        parser.add_argument("--min-support-score", type=int, default=10)
        parser.add_argument("--min-support-length", type=int, default=30)

    @classmethod
    def from_namespace(cls, args) -> "RedditSource":
        return cls(
            dataset=args.dataset,
            subreddit=args.subreddit,
            min_body_length=args.min_body_length,
            min_item_score=args.min_item_score,
            min_support_score=args.min_support_score,
            min_support_length=args.min_support_length,
        )

    @classmethod
    def from_config(cls, dataset: str, config: dict[str, Any]) -> "RedditSource":
        return cls(dataset=dataset, **config)

    def to_config(self) -> dict[str, Any]:
        return {
            "subreddit": self.subreddit,
            "min_body_length": self.min_body_length,
            "min_item_score": self.min_item_score,
            "min_support_score": self.min_support_score,
            "min_support_length": self.min_support_length,
        }

    def default_dataset_description(self) -> str:
        return f"Reddit self-post threads and top comments from r/{self.subreddit}"

    def default_item_label(self) -> str:
        return "thread"

    def default_supporting_label(self) -> str:
        return "comment"

    def _make_client(self):
        from dotenv import load_dotenv
        import praw

        load_dotenv()
        return praw.Reddit(
            client_id=os.environ["REDDIT_CLIENT_ID"],
            client_secret=os.environ["REDDIT_CLIENT_SECRET"],
            user_agent=os.environ["REDDIT_USER_AGENT"],
        )

    def build_index(self) -> list[dict[str, Any]]:
        reddit = self._make_client()
        subreddit = reddit.subreddit(self.subreddit)
        seen: dict[str, dict[str, Any]] = {}

        for method, kwargs in DEFAULT_LISTINGS:
            listing = getattr(subreddit, method)(**kwargs)
            for post in listing:
                if post.id in seen:
                    continue
                if not post.is_self:
                    continue

                body = (post.selftext or "").strip()
                if body in REMOVED_MARKERS or len(body) < self.min_body_length:
                    continue
                if post.score < self.min_item_score:
                    continue

                seen[post.id] = {
                    "id": post.id,
                    "title": post.title,
                    "body": body,
                    "score": post.score,
                    "support_count": post.num_comments,
                    "url": f"https://reddit.com{post.permalink}",
                    "created_utc": int(post.created_utc),
                    "created_date": datetime.fromtimestamp(
                        post.created_utc, tz=timezone.utc
                    ).strftime("%Y-%m-%d"),
                    "extra": {"subreddit": self.subreddit},
                }

        return sorted(seen.values(), key=lambda item: -item["score"])

    def fetch_record(self, meta: dict[str, Any]) -> dict[str, Any]:
        reddit = self._make_client()
        submission = reddit.submission(id=meta["id"])
        submission.comments.replace_more(limit=0)

        supporting_texts = []
        for comment in submission.comments.list():
            body = (comment.body or "").strip()
            if body in REMOVED_MARKERS or len(body) < self.min_support_length:
                continue
            if comment.score is None or comment.score < self.min_support_score:
                continue
            supporting_texts.append(
                {
                    "id": comment.id,
                    "parent_id": comment.parent_id,
                    "body": body,
                    "score": comment.score,
                    "created_utc": int(comment.created_utc),
                }
            )

        record = dict(meta)
        record["supporting_texts"] = supporting_texts
        record["support_count"] = len(supporting_texts)
        return record
