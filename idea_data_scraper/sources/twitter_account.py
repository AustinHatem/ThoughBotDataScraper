from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from ..twitterapi_io import (
    coerce_int,
    engagement_score,
    get_replies_page,
    get_thread_context_page,
    get_user_info,
    get_user_timeline_page,
    parse_created_at,
    strip_username,
    tweet_author_id,
    tweet_author_username,
    tweet_conversation_id,
    tweet_is_reply,
    tweet_is_retweet,
    tweet_quote_text,
    tweet_text,
    tweet_url,
)
from .base import BaseSource, register_source


@register_source
@dataclass
class TwitterAccountSource(BaseSource):
    name = "twitter_account"

    username: str
    max_items: int = 100
    scan_limit: int = 300
    min_text_length: int = 20
    include_replies: bool = False
    include_parent_tweet: bool = False
    include_thread_context: bool = True
    max_thread_tweets: int = 12
    max_thread_pages: int = 4
    max_supporting_replies: int = 0
    max_reply_pages: int = 2
    min_reply_score: int = 5

    @classmethod
    def add_arguments(cls, parser) -> None:
        parser.add_argument("--dataset", required=True, help="Dataset slug for output files.")
        parser.add_argument("--username", required=True, help="Twitter/X handle without the @ sign.")
        parser.add_argument("--max-items", type=int, default=100)
        parser.add_argument(
            "--scan-limit",
            type=int,
            default=300,
            help="How many recent timeline tweets to scan before ranking by engagement.",
        )
        parser.add_argument("--min-text-length", type=int, default=20)
        parser.add_argument(
            "--include-replies",
            action="store_true",
            help="Allow reply tweets into the candidate set.",
        )
        parser.add_argument(
            "--include-parent-tweet",
            action="store_true",
            help="Ask the API to include the parent tweet when a timeline item is a reply.",
        )
        parser.add_argument(
            "--no-thread-context",
            action="store_true",
            help="Skip thread-context enrichment for selected tweets.",
        )
        parser.add_argument("--max-thread-tweets", type=int, default=12)
        parser.add_argument("--max-thread-pages", type=int, default=4)
        parser.add_argument(
            "--max-supporting-replies",
            type=int,
            default=0,
            help="Fetch up to this many top audience replies per selected tweet.",
        )
        parser.add_argument("--max-reply-pages", type=int, default=2)
        parser.add_argument("--min-reply-score", type=int, default=5)

    @classmethod
    def from_namespace(cls, args) -> "TwitterAccountSource":
        return cls(
            dataset=args.dataset,
            username=strip_username(args.username),
            max_items=args.max_items,
            scan_limit=max(args.scan_limit, args.max_items),
            min_text_length=args.min_text_length,
            include_replies=args.include_replies,
            include_parent_tweet=args.include_parent_tweet,
            include_thread_context=not args.no_thread_context,
            max_thread_tweets=args.max_thread_tweets,
            max_thread_pages=args.max_thread_pages,
            max_supporting_replies=args.max_supporting_replies,
            max_reply_pages=args.max_reply_pages,
            min_reply_score=args.min_reply_score,
        )

    @classmethod
    def from_config(cls, dataset: str, config: dict[str, Any]) -> "TwitterAccountSource":
        config = dict(config)
        config["username"] = strip_username(config["username"])
        config["scan_limit"] = max(int(config.get("scan_limit", 300)), int(config.get("max_items", 100)))
        return cls(dataset=dataset, **config)

    def to_config(self) -> dict[str, Any]:
        return {
            "username": strip_username(self.username),
            "max_items": self.max_items,
            "scan_limit": max(self.scan_limit, self.max_items),
            "min_text_length": self.min_text_length,
            "include_replies": self.include_replies,
            "include_parent_tweet": self.include_parent_tweet,
            "include_thread_context": self.include_thread_context,
            "max_thread_tweets": self.max_thread_tweets,
            "max_thread_pages": self.max_thread_pages,
            "max_supporting_replies": self.max_supporting_replies,
            "max_reply_pages": self.max_reply_pages,
            "min_reply_score": self.min_reply_score,
        }

    def default_dataset_description(self) -> str:
        return (
            f"Recent tweets from @{strip_username(self.username)}, scanned from the account timeline and "
            f"ranked by engagement for idea mining"
        )

    def default_item_label(self) -> str:
        return "tweet"

    def default_supporting_label(self) -> str:
        return "reply"

    def _iter_timeline(self, user_id: str) -> list[dict[str, Any]]:
        tweets: list[dict[str, Any]] = []
        seen: set[str] = set()
        cursor: str | None = None

        while len(tweets) < self.scan_limit:
            payload = get_user_timeline_page(
                user_id=user_id,
                include_replies=self.include_replies,
                include_parent_tweet=self.include_parent_tweet,
                cursor=cursor,
            )
            batch = payload.get("tweets")
            if not isinstance(batch, list) or not batch:
                break

            added_this_page = 0
            for tweet in batch:
                if not isinstance(tweet, dict):
                    continue
                tweet_id = str(tweet.get("id") or "").strip()
                if not tweet_id or tweet_id in seen:
                    continue
                seen.add(tweet_id)
                tweets.append(tweet)
                added_this_page += 1
                if len(tweets) >= self.scan_limit:
                    break

            next_cursor = str(payload.get("next_cursor") or "").strip() or None
            if not payload.get("has_next_page") or not next_cursor or next_cursor == cursor:
                break
            if added_this_page == 0:
                break
            cursor = next_cursor

        return tweets

    def _format_created_date(self, created_utc: int | None) -> str:
        if created_utc is None:
            return ""
        return datetime.fromtimestamp(created_utc, tz=timezone.utc).strftime("%Y-%m-%d")

    def _title_for_tweet(self, created_utc: int | None) -> str:
        date = self._format_created_date(created_utc)
        if date:
            return f"@{strip_username(self.username)} tweet on {date}"
        return f"@{strip_username(self.username)} tweet"

    def _to_index_record(self, tweet: dict[str, Any], user: dict[str, Any]) -> dict[str, Any] | None:
        text = tweet_text(tweet)
        if len(text) < self.min_text_length:
            return None
        if tweet_is_retweet(tweet):
            return None
        if not self.include_replies and tweet_is_reply(tweet):
            return None

        tweet_id = str(tweet.get("id") or "").strip()
        if not tweet_id:
            return None

        created_utc = parse_created_at(tweet.get("createdAt"))
        user_id = str(user.get("id") or "").strip()
        username = strip_username(str(user.get("userName") or self.username))

        return {
            "id": tweet_id,
            "title": self._title_for_tweet(created_utc),
            "body": text,
            "score": engagement_score(tweet),
            "url": tweet_url(tweet),
            "created_utc": created_utc,
            "created_date": self._format_created_date(created_utc),
            "support_count": coerce_int(tweet.get("replyCount")),
            "extra": {
                "username": username,
                "user_id": user_id,
                "likes": coerce_int(tweet.get("likeCount")),
                "retweets": coerce_int(tweet.get("retweetCount")),
                "replies": coerce_int(tweet.get("replyCount")),
                "quotes": coerce_int(tweet.get("quoteCount")),
                "views": coerce_int(tweet.get("viewCount")),
                "conversation_id": tweet_conversation_id(tweet) or tweet_id,
                "is_reply": tweet_is_reply(tweet),
                "quote_text": tweet_quote_text(tweet),
            },
        }

    def _thread_followups(self, meta: dict[str, Any]) -> list[str]:
        if not self.include_thread_context:
            return []

        root_id = str(meta.get("id") or "").strip()
        if not root_id:
            return []

        user_id = str(meta.get("extra", {}).get("user_id") or "").strip()
        conversation_id = str(meta.get("extra", {}).get("conversation_id") or root_id).strip()
        cursor: str | None = None
        seen: set[str] = {root_id}
        items: list[dict[str, Any]] = []

        for _ in range(max(self.max_thread_pages, 1)):
            payload = get_thread_context_page(tweet_id=root_id, cursor=cursor)
            batch = payload.get("replies")
            if not isinstance(batch, list) or not batch:
                break

            added_this_page = 0
            for tweet in batch:
                if not isinstance(tweet, dict):
                    continue
                tweet_id = str(tweet.get("id") or "").strip()
                if not tweet_id or tweet_id in seen:
                    continue
                seen.add(tweet_id)

                if tweet_author_id(tweet) != user_id:
                    continue
                if tweet_conversation_id(tweet) != conversation_id:
                    continue
                if tweet_is_retweet(tweet):
                    continue

                text = tweet_text(tweet)
                if not text:
                    continue

                items.append(tweet)
                added_this_page += 1

            next_cursor = str(payload.get("next_cursor") or "").strip() or None
            if not payload.get("has_next_page") or not next_cursor or next_cursor == cursor:
                break
            if added_this_page == 0:
                break
            cursor = next_cursor

        items.sort(key=lambda item: parse_created_at(item.get("createdAt")) or 0)
        return [tweet_text(item) for item in items[: max(self.max_thread_tweets - 1, 0)]]

    def _supporting_replies(self, meta: dict[str, Any]) -> list[dict[str, Any]]:
        if self.max_supporting_replies <= 0:
            return []
        if bool(meta.get("extra", {}).get("is_reply")):
            return []

        root_id = str(meta.get("id") or "").strip()
        user_id = str(meta.get("extra", {}).get("user_id") or "").strip()
        cursor: str | None = None
        replies: list[dict[str, Any]] = []
        seen: set[str] = set()

        for _ in range(max(self.max_reply_pages, 1)):
            payload = get_replies_page(tweet_id=root_id, cursor=cursor, query_type="Likes")
            batch = payload.get("replies")
            if not isinstance(batch, list) or not batch:
                break

            added_this_page = 0
            for reply in batch:
                if not isinstance(reply, dict):
                    continue
                reply_id = str(reply.get("id") or "").strip()
                if not reply_id or reply_id in seen:
                    continue
                seen.add(reply_id)

                if tweet_author_id(reply) == user_id:
                    continue
                if tweet_is_retweet(reply):
                    continue

                text = tweet_text(reply)
                if not text:
                    continue

                score = engagement_score(reply)
                if score < self.min_reply_score:
                    continue

                replies.append(
                    {
                        "id": reply_id,
                        "parent_id": str(reply.get("inReplyToId") or "").strip() or root_id,
                        "body": text,
                        "score": score,
                        "created_utc": parse_created_at(reply.get("createdAt")),
                        "extra": {
                            "username": tweet_author_username(reply),
                            "likes": coerce_int(reply.get("likeCount")),
                            "replies": coerce_int(reply.get("replyCount")),
                            "retweets": coerce_int(reply.get("retweetCount")),
                        },
                    }
                )
                added_this_page += 1
                if len(replies) >= self.max_supporting_replies:
                    return replies

            next_cursor = str(payload.get("next_cursor") or "").strip() or None
            if not payload.get("has_next_page") or not next_cursor or next_cursor == cursor:
                break
            if added_this_page == 0:
                break
            cursor = next_cursor

        return replies

    def build_index(self) -> list[dict[str, Any]]:
        user = get_user_info(self.username)
        candidates = []
        for tweet in self._iter_timeline(str(user["id"])):
            record = self._to_index_record(tweet, user)
            if record is not None:
                candidates.append(record)

        candidates.sort(key=lambda item: -item["score"])
        return candidates[: self.max_items]

    def fetch_record(self, meta: dict[str, Any]) -> dict[str, Any]:
        body_parts = [str(meta.get("body") or "").strip()]

        quote_text = str(meta.get("extra", {}).get("quote_text") or "").strip()
        if quote_text:
            body_parts.append(f"[Quoted tweet]\n{quote_text}")

        followups = self._thread_followups(meta)
        if followups:
            numbered = "\n".join(f"{index}. {text}" for index, text in enumerate(followups, start=1))
            body_parts.append(f"[Thread follow-ups]\n{numbered}")

        body = "\n\n".join(part for part in body_parts if part).strip()
        record = dict(meta)
        record["body"] = body
        record["supporting_texts"] = self._supporting_replies(meta)
        record["support_count"] = max(
            coerce_int(meta.get("support_count")),
            len(record["supporting_texts"]),
        )
        return record
