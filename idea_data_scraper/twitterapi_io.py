from __future__ import annotations

import os
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from dotenv import load_dotenv


load_dotenv()

BASE_URL = "https://api.twitterapi.io"
DEFAULT_TIMEOUT = 30.0


def get_api_key() -> str:
    for key in ("TWITTER_API_IO", "TWITTER_API_IO_API_KEY"):
        value = os.environ.get(key)
        if value:
            return value
    raise RuntimeError("Missing env var TWITTER_API_IO (or TWITTER_API_IO_API_KEY)")


def _clean_params(params: dict[str, Any] | None) -> dict[str, Any]:
    if not params:
        return {}
    return {key: value for key, value in params.items() if value is not None}


def request_json(path: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]:
    response = httpx.get(
        f"{BASE_URL}{path}",
        headers={"X-API-Key": get_api_key()},
        params=_clean_params(params),
        timeout=DEFAULT_TIMEOUT,
    )
    if response.status_code != 200:
        raise RuntimeError(f"twitterapi.io {response.status_code}: {response.text[:400]}")

    payload = response.json()
    if isinstance(payload, dict) and payload.get("status") == "error":
        message = payload.get("msg") or payload.get("message") or "Unknown API error"
        raise RuntimeError(str(message))
    return payload


def _flatten_list_payload(
    payload: dict[str, Any],
    key: str,
    *,
    fallback_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    if isinstance(payload.get(key), list):
        return payload

    for fallback_key in fallback_keys:
        if isinstance(payload.get(fallback_key), list):
            flattened = dict(payload)
            flattened[key] = payload.get(fallback_key)
            return flattened

    data = payload.get("data")
    if isinstance(data, dict):
        if isinstance(data.get(key), list):
            flattened = dict(payload)
            flattened[key] = data.get(key)
            return flattened
        for fallback_key in fallback_keys:
            if isinstance(data.get(fallback_key), list):
                flattened = dict(payload)
                flattened[key] = data.get(fallback_key)
                return flattened
    return payload


def strip_username(username: str) -> str:
    cleaned = username.strip()
    if cleaned.startswith("@"):
        cleaned = cleaned[1:]
    if not cleaned:
        raise ValueError("username cannot be empty")
    return cleaned


def parse_created_at(value: Any) -> int | None:
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        return int(value)

    text = str(value).strip()
    if not text:
        return None

    iso_candidate = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(iso_candidate)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return int(parsed.timestamp())
    except ValueError:
        pass

    try:
        return int(parsedate_to_datetime(text).timestamp())
    except (TypeError, ValueError, IndexError):
        return None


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


def tweet_text(tweet: dict[str, Any]) -> str:
    return str(tweet.get("text") or "").strip()


def tweet_author_id(tweet: dict[str, Any]) -> str:
    author = tweet.get("author")
    if isinstance(author, dict):
        return str(author.get("id") or "").strip()
    return ""


def tweet_author_username(tweet: dict[str, Any]) -> str:
    author = tweet.get("author")
    if isinstance(author, dict):
        return str(author.get("userName") or "").strip()
    return ""


def tweet_is_reply(tweet: dict[str, Any]) -> bool:
    if bool(tweet.get("isReply")):
        return True
    return bool(tweet.get("inReplyToId"))


def tweet_is_retweet(tweet: dict[str, Any]) -> bool:
    if bool(tweet.get("isRetweet")):
        return True
    return tweet.get("retweeted_tweet") not in (None, "", [])


def tweet_conversation_id(tweet: dict[str, Any]) -> str:
    return str(tweet.get("conversationId") or "").strip()


def tweet_quote_text(tweet: dict[str, Any]) -> str:
    quoted = tweet.get("quoted_tweet")
    if isinstance(quoted, dict):
        return str(quoted.get("text") or "").strip()
    return ""


def tweet_url(tweet: dict[str, Any]) -> str:
    return str(tweet.get("url") or "").strip()


def engagement_score(tweet: dict[str, Any]) -> int:
    likes = coerce_int(tweet.get("likeCount"))
    retweets = coerce_int(tweet.get("retweetCount"))
    replies = coerce_int(tweet.get("replyCount"))
    quotes = coerce_int(tweet.get("quoteCount"))
    return likes + (retweets * 2) + (replies * 3) + quotes


def get_user_info(username: str) -> dict[str, Any]:
    payload = request_json("/twitter/user/info", params={"userName": strip_username(username)})
    data = payload.get("data")
    if not isinstance(data, dict) or not str(data.get("id") or "").strip():
        raise RuntimeError(f"twitterapi.io did not return user info for @{strip_username(username)}")
    return data


def get_user_timeline_page(
    *,
    user_id: str,
    include_replies: bool,
    include_parent_tweet: bool,
    cursor: str | None,
) -> dict[str, Any]:
    payload = request_json(
        "/twitter/user/tweet_timeline",
        params={
            "userId": user_id,
            "includeReplies": str(include_replies).lower(),
            "includeParentTweet": str(include_parent_tweet).lower(),
            "cursor": cursor or "",
        },
    )
    return _flatten_list_payload(payload, "tweets")


def get_thread_context_page(*, tweet_id: str, cursor: str | None) -> dict[str, Any]:
    payload = request_json(
        "/twitter/tweet/thread_context",
        params={"tweetId": tweet_id, "cursor": cursor or ""},
    )
    return _flatten_list_payload(payload, "replies", fallback_keys=("tweets",))


def get_replies_page(
    *,
    tweet_id: str,
    cursor: str | None,
    query_type: str = "Likes",
) -> dict[str, Any]:
    payload = request_json(
        "/twitter/tweet/replies/v2",
        params={
            "tweetId": tweet_id,
            "cursor": cursor or "",
            "queryType": query_type,
        },
    )
    return _flatten_list_payload(payload, "replies", fallback_keys=("tweets",))
