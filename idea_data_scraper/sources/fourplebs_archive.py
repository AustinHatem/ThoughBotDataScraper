from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..fourplebs import FourplebsClient, coerce_int, extract_post_text, format_created_date, thread_url
from .base import BaseSource, register_source


@register_source
@dataclass
class FourplebsArchiveSource(BaseSource):
    name = "fourplebs_archive"

    board: str = "trv"
    max_items: int = 1000
    min_text_length: int = 20
    max_supporting_posts: int = 100
    search_delay_seconds: float = 12.0
    thread_delay_seconds: float = 1.0
    max_retries: int = 5
    start_date: str | None = None
    end_date: str | None = None
    _fetch_client: FourplebsClient | None = field(default=None, init=False, repr=False, compare=False)

    @classmethod
    def add_arguments(cls, parser) -> None:
        parser.add_argument("--dataset", required=True, help="Dataset slug for output files.")
        parser.add_argument("--board", default="trv", help="4plebs board shortname, like trv or tg.")
        parser.add_argument(
            "--max-items",
            type=int,
            default=1000,
            help="Newest OP threads to index. Current implementation supports up to 1000 per query.",
        )
        parser.add_argument(
            "--min-text-length",
            type=int,
            default=20,
            help="Skip threads whose OP title+body text is shorter than this.",
        )
        parser.add_argument(
            "--max-supporting-posts",
            type=int,
            default=100,
            help="Keep up to this many reply posts per thread. Use 0 to keep all text replies.",
        )
        parser.add_argument(
            "--search-delay-seconds",
            type=float,
            default=12.0,
            help="Delay between search-page requests to avoid archive rate limits.",
        )
        parser.add_argument(
            "--thread-delay-seconds",
            type=float,
            default=1.0,
            help="Delay between full-thread fetches.",
        )
        parser.add_argument("--max-retries", type=int, default=5)
        parser.add_argument(
            "--start-date",
            default=None,
            help="Optional lower date bound in YYYY-MM-DD format.",
        )
        parser.add_argument(
            "--end-date",
            default=None,
            help="Optional upper date bound in YYYY-MM-DD format.",
        )

    @classmethod
    def from_namespace(cls, args) -> "FourplebsArchiveSource":
        board = str(args.board or "").strip().lower()
        if not board:
            raise ValueError("--board cannot be empty")
        if args.max_items < 1:
            raise ValueError("--max-items must be at least 1")
        if args.max_items > 1000:
            raise ValueError(
                "--max-items currently tops out at 1000 for one archive query. "
                "We can add date-window batching later for larger backfills."
            )
        return cls(
            dataset=args.dataset,
            board=board,
            max_items=args.max_items,
            min_text_length=max(int(args.min_text_length), 0),
            max_supporting_posts=max(int(args.max_supporting_posts), 0),
            search_delay_seconds=float(args.search_delay_seconds),
            thread_delay_seconds=float(args.thread_delay_seconds),
            max_retries=int(args.max_retries),
            start_date=args.start_date or None,
            end_date=args.end_date or None,
        )

    @classmethod
    def from_config(cls, dataset: str, config: dict[str, Any]) -> "FourplebsArchiveSource":
        config = dict(config)
        config["board"] = str(config.get("board") or "trv").strip().lower()
        config["max_items"] = min(max(int(config.get("max_items", 1000)), 1), 1000)
        config["min_text_length"] = max(int(config.get("min_text_length", 20)), 0)
        config["max_supporting_posts"] = max(int(config.get("max_supporting_posts", 100)), 0)
        config["search_delay_seconds"] = float(config.get("search_delay_seconds", 12.0))
        config["thread_delay_seconds"] = float(config.get("thread_delay_seconds", 1.0))
        config["max_retries"] = max(int(config.get("max_retries", 5)), 1)
        config["start_date"] = config.get("start_date") or None
        config["end_date"] = config.get("end_date") or None
        return cls(dataset=dataset, **config)

    def to_config(self) -> dict[str, Any]:
        return {
            "board": self.board,
            "max_items": min(max(int(self.max_items), 1), 1000),
            "min_text_length": max(int(self.min_text_length), 0),
            "max_supporting_posts": max(int(self.max_supporting_posts), 0),
            "search_delay_seconds": float(self.search_delay_seconds),
            "thread_delay_seconds": float(self.thread_delay_seconds),
            "max_retries": max(int(self.max_retries), 1),
            "start_date": self.start_date,
            "end_date": self.end_date,
        }

    def default_dataset_description(self) -> str:
        direction = "newest-first" if not self.start_date and not self.end_date else "date-bounded"
        return (
            f"Archived 4chan /{self.board}/ threads and replies from 4plebs, collected in "
            f"{direction} order for idea mining"
        )

    def default_item_label(self) -> str:
        return "thread"

    def default_supporting_label(self) -> str:
        return "reply"

    def default_output_goal(self) -> str:
        return (
            "Extract atomic, tweet-sized travel ideas, warnings, tradeoffs, anecdotes, and patterns "
            "from archived 4chan threads. Separate firsthand experience from vague speculation when possible."
        )

    def default_voice_context(self) -> str:
        return (
            "Preserve concrete observations and useful edge from the source, but do not amplify slurs or "
            "throwaway hostility unless that hostility is central to the actual idea being expressed."
        )

    def _fallback_title(self, created_utc: int | None) -> str:
        date = format_created_date(created_utc)
        if date:
            return f"/{self.board}/ thread on {date}"
        return f"/{self.board}/ archived thread"

    def _combined_text(self, title: str, body: str) -> str:
        return " ".join(part for part in (title, body) if part).strip()

    def _index_record(self, post: dict[str, Any]) -> dict[str, Any] | None:
        thread_num = str(post.get("thread_num") or post.get("num") or "").strip()
        if not thread_num:
            return None

        created_utc = coerce_int(post.get("timestamp")) or None
        raw_title, raw_body = extract_post_text(post)
        if len(self._combined_text(raw_title, raw_body)) < self.min_text_length:
            return None

        reply_count = coerce_int(post.get("replies"))
        image_count = coerce_int(post.get("images"))

        return {
            "id": thread_num,
            "title": raw_title or self._fallback_title(created_utc),
            "body": raw_body,
            "score": created_utc or 0,
            "url": thread_url(self.board, thread_num),
            "created_utc": created_utc,
            "created_date": format_created_date(created_utc),
            "support_count": reply_count,
            "extra": {
                "board": self.board,
                "reply_count": reply_count,
                "image_count": image_count,
                "sticky": bool(coerce_int(post.get("sticky"))),
                "archived_on": coerce_int(post.get("archived_on")) or None,
            },
        }

    def _reply_body(self, post: dict[str, Any]) -> str:
        reply_title, reply_body = extract_post_text(post)
        if reply_title and reply_body:
            return f"{reply_title}\n\n{reply_body}"
        return reply_body or reply_title

    def _get_fetch_client(self) -> FourplebsClient:
        if self._fetch_client is None:
            self._fetch_client = FourplebsClient(
                board=self.board,
                search_delay_seconds=self.search_delay_seconds,
                thread_delay_seconds=self.thread_delay_seconds,
                max_retries=self.max_retries,
            )
        return self._fetch_client

    def build_index(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        max_pages = max(1, (self.max_items + 24) // 25)

        with FourplebsClient(
            board=self.board,
            search_delay_seconds=self.search_delay_seconds,
            thread_delay_seconds=self.thread_delay_seconds,
            max_retries=self.max_retries,
        ) as client:
            for page in range(1, max_pages + 1):
                posts, _meta = client.search_threads_page(
                    page=page,
                    start_date=self.start_date,
                    end_date=self.end_date,
                )
                if not posts:
                    break

                added_this_page = 0
                for post in posts:
                    record = self._index_record(post)
                    if record is None or record["id"] in seen_ids:
                        continue
                    seen_ids.add(record["id"])
                    records.append(record)
                    added_this_page += 1
                    if len(records) >= self.max_items:
                        break

                if len(records) >= self.max_items or added_this_page == 0:
                    break

        return records[: self.max_items]

    def fetch_record(self, meta: dict[str, Any]) -> dict[str, Any]:
        thread_num = str(meta.get("id") or "").strip()
        if not thread_num:
            raise ValueError("missing thread id")

        payload = self._get_fetch_client().get_thread(thread_num=thread_num)

        op = payload["op"]
        created_utc = coerce_int(op.get("timestamp")) or None
        raw_title, raw_body = extract_post_text(op)
        replies = [post for post in payload["posts"].values() if isinstance(post, dict)]
        replies.sort(key=lambda item: (coerce_int(item.get("timestamp")), str(item.get("num") or "")))

        supporting_texts: list[dict[str, Any]] = []
        for index, reply in enumerate(replies):
            reply_id = str(reply.get("num") or "").strip()
            if not reply_id:
                continue

            body = self._reply_body(reply)
            if not body:
                continue

            supporting_texts.append(
                {
                    "id": reply_id,
                    "parent_id": thread_num,
                    "body": body,
                    "score": max(len(replies) - index, 1),
                    "created_utc": coerce_int(reply.get("timestamp")) or None,
                    "extra": {
                        "board": self.board,
                        "image_count": coerce_int(reply.get("images")),
                        "reply_reference_count": coerce_int(reply.get("replies")),
                    },
                }
            )

        if self.max_supporting_posts > 0:
            supporting_texts = supporting_texts[: self.max_supporting_posts]

        title = raw_title or str(meta.get("title") or "").strip() or self._fallback_title(created_utc)
        body = raw_body or str(meta.get("body") or "").strip()
        if len(self._combined_text(raw_title, raw_body)) < self.min_text_length and not body:
            raise ValueError(f"thread {thread_num} had no usable OP text")

        record = dict(meta)
        record.update(
            {
                "title": title,
                "body": body,
                "url": thread_url(self.board, thread_num),
                "created_utc": created_utc,
                "created_date": format_created_date(created_utc),
                "supporting_texts": supporting_texts,
                "support_count": max(
                    coerce_int(meta.get("support_count")),
                    len(supporting_texts),
                    len(replies),
                ),
                "extra": {
                    **dict(meta.get("extra") or {}),
                    "board": self.board,
                    "reply_count_total": len(replies),
                    "reply_count_kept": len(supporting_texts),
                    "image_count": coerce_int(op.get("images")),
                    "archived_on": coerce_int(op.get("archived_on")) or None,
                },
            }
        )
        return record
