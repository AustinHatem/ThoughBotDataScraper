from __future__ import annotations

import html
import time
from datetime import datetime, timezone
from typing import Any

from curl_cffi import requests as crequests
from curl_cffi.requests.exceptions import RequestException


BASE_URL = "https://archive.4plebs.org"
DEFAULT_TIMEOUT = 60.0
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/plain,*/*",
}


def coerce_int(value: Any) -> int:
    if value in (None, ""):
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip()
    if not text:
        return 0
    try:
        return int(float(text))
    except ValueError:
        return 0


def clean_text(value: Any) -> str:
    text = html.unescape(str(value or "")).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\xa0", " ")
    lines = [line.rstrip() for line in text.split("\n")]

    collapsed: list[str] = []
    blank_run = 0
    for line in lines:
        if line.strip():
            blank_run = 0
            collapsed.append(line)
            continue
        blank_run += 1
        if blank_run <= 1:
            collapsed.append("")

    return "\n".join(collapsed).strip()


def format_created_date(created_utc: int | None) -> str:
    if created_utc is None:
        return ""
    return datetime.fromtimestamp(created_utc, tz=timezone.utc).strftime("%Y-%m-%d")


def thread_url(board: str, thread_num: str) -> str:
    return f"{BASE_URL}/{board}/thread/{thread_num}/"


def extract_post_text(post: dict[str, Any]) -> tuple[str, str]:
    title = clean_text(post.get("title"))
    body = clean_text(post.get("comment_sanitized") or post.get("comment"))
    return title, body


class FourplebsClient:
    def __init__(
        self,
        *,
        board: str,
        search_delay_seconds: float = 12.0,
        thread_delay_seconds: float = 1.0,
        max_retries: int = 5,
    ) -> None:
        self.board = board.strip().lower()
        if not self.board:
            raise ValueError("board cannot be empty")

        self.search_delay_seconds = max(float(search_delay_seconds), 0.0)
        self.thread_delay_seconds = max(float(thread_delay_seconds), 0.0)
        self.max_retries = max(int(max_retries), 1)
        self._last_request_at: dict[str, float] = {"search": 0.0, "thread": 0.0}
        headers = dict(DEFAULT_HEADERS)
        headers["Referer"] = f"{BASE_URL}/{self.board}/search/"
        # curl-cffi impersonates a real Chrome TLS fingerprint, which is enough
        # to bypass 4plebs' Cloudflare check without solving a JS challenge.
        # ~17x faster than cloudscraper for this workload.
        self._client = crequests.Session(impersonate="chrome")
        self._client.headers.update(headers)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "FourplebsClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _pace(self, kind: str) -> None:
        minimum = self.search_delay_seconds if kind == "search" else self.thread_delay_seconds
        if minimum <= 0:
            return
        elapsed = time.monotonic() - self._last_request_at[kind]
        if elapsed < minimum:
            time.sleep(minimum - elapsed)

    def _request_json(
        self,
        path: str,
        *,
        params: dict[str, Any],
        kind: str,
    ) -> dict[str, Any]:
        cleaned = {key: value for key, value in params.items() if value not in (None, "")}
        last_error: str | None = None

        for attempt in range(self.max_retries):
            self._pace(kind)
            try:
                response = self._client.get(
                    f"{BASE_URL}{path}", params=cleaned, timeout=DEFAULT_TIMEOUT
                )
            except RequestException as exc:
                last_error = str(exc)
                if attempt + 1 >= self.max_retries:
                    break
                time.sleep(min(2**attempt, 20))
                continue

            self._last_request_at[kind] = time.monotonic()

            if response.status_code == 200:
                payload = response.json()
                if not isinstance(payload, dict):
                    raise RuntimeError(f"4plebs returned a non-object payload for {path}")
                return payload

            # 403 added: 4plebs sometimes serves a transient Cloudflare challenge that
            # cloudscraper will resolve on a subsequent attempt.
            if response.status_code in {403, 429, 500, 502, 503, 504}:
                last_error = f"4plebs {response.status_code}: {response.text[:200]}"
                if attempt + 1 >= self.max_retries:
                    break
                retry_after = coerce_int(response.headers.get("Retry-After"))
                pause = retry_after if retry_after > 0 else min(5 * (2**attempt), 20)
                time.sleep(pause)
                continue

            raise RuntimeError(f"4plebs {response.status_code}: {response.text[:400]}")

        raise RuntimeError(last_error or f"4plebs request failed for {path}")

    def search_threads_page(
        self,
        *,
        page: int,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        payload = self._request_json(
            "/_/api/chan/search/",
            params={
                "boards": self.board,
                "type": "op",
                "results": "thread",
                "order": "desc",
                "page": page,
                "start": start_date,
                "end": end_date,
            },
            kind="search",
        )
        block = payload.get("0")
        posts: list[dict[str, Any]] = []
        if isinstance(block, dict):
            raw_posts = block.get("posts")
            if isinstance(raw_posts, list):
                posts = [post for post in raw_posts if isinstance(post, dict)]
        meta = payload.get("meta")
        if not isinstance(meta, dict):
            meta = {}
        return posts, meta

    def get_thread(self, *, thread_num: str) -> dict[str, Any]:
        payload = self._request_json(
            "/_/api/chan/thread/",
            params={"board": self.board, "num": thread_num},
            kind="thread",
        )
        block = payload.get(str(thread_num))
        if not isinstance(block, dict):
            block = next((value for value in payload.values() if isinstance(value, dict)), None)
        if not isinstance(block, dict):
            raise RuntimeError(f"Thread {thread_num} was missing from the 4plebs response")
        op = block.get("op")
        if not isinstance(op, dict):
            raise RuntimeError(f"Thread {thread_num} had no OP object")
        posts = block.get("posts")
        if not isinstance(posts, dict):
            posts = {}
        return {"op": op, "posts": posts}
