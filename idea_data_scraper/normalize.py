from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def _coerce_string(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _coerce_score(value: Any) -> int | float:
    if value in (None, ""):
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    text = str(value).strip()
    if not text:
        return 0
    try:
        if "." in text:
            return float(text)
        return int(text)
    except ValueError:
        return 0


def _coerce_timestamp(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalize_supporting_text(item: dict[str, Any]) -> dict[str, Any]:
    body = _coerce_string(item.get("body")).strip()
    identifier = _coerce_string(item.get("id")).strip()
    if not identifier:
        raise ValueError("supporting text is missing an id")
    if not body:
        raise ValueError(f"supporting text {identifier} is missing body text")

    output: dict[str, Any] = {
        "id": identifier,
        "body": body,
        "score": _coerce_score(item.get("score", 0)),
    }
    parent_id = item.get("parent_id")
    if parent_id not in (None, ""):
        output["parent_id"] = _coerce_string(parent_id)
    created_utc = _coerce_timestamp(item.get("created_utc"))
    if created_utc is not None:
        output["created_utc"] = created_utc
    if item.get("extra"):
        output["extra"] = item["extra"]
    return output


def normalize_record(
    record: dict[str, Any],
    *,
    source_name: str,
    dataset: str,
    include_supporting: bool,
) -> dict[str, Any]:
    identifier = _coerce_string(record.get("id")).strip()
    if not identifier:
        raise ValueError("record is missing an id")

    title = _coerce_string(record.get("title")).strip()
    body = _coerce_string(record.get("body")).strip()
    if not title and not body:
        raise ValueError(f"record {identifier} is missing both title and body")

    created_utc = _coerce_timestamp(record.get("created_utc"))
    created_date = _coerce_string(record.get("created_date")).strip()
    if not created_date and created_utc is not None:
        created_date = datetime.fromtimestamp(created_utc, tz=timezone.utc).strftime("%Y-%m-%d")

    output: dict[str, Any] = {
        "id": identifier,
        "title": title,
        "body": body,
        "score": _coerce_score(record.get("score", 0)),
        "source_name": source_name,
        "dataset": dataset,
    }

    url = _coerce_string(record.get("url")).strip()
    if url:
        output["url"] = url
    if created_utc is not None:
        output["created_utc"] = created_utc
    if created_date:
        output["created_date"] = created_date

    support_count = record.get("support_count", record.get("num_comments"))
    if support_count not in (None, ""):
        output["support_count"] = _coerce_score(support_count)

    if record.get("extra"):
        output["extra"] = record["extra"]

    if include_supporting:
        raw_supporting = record.get("supporting_texts")
        if raw_supporting is None:
            raw_supporting = record.get("comments", [])
        normalized_supporting = [normalize_supporting_text(item) for item in raw_supporting]
        output["supporting_texts"] = normalized_supporting
        if "support_count" not in output:
            output["support_count"] = len(normalized_supporting)

    return output
