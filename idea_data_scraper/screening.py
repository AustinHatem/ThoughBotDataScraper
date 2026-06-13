from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from .io_utils import append_jsonl, count_jsonl, iter_jsonl, read_json, write_json
from .manifest import load_manifest, save_manifest
from .paths import DatasetPaths


MAX_SCREEN_BODY_CHARS = 1800
SCREEN_LABELS = {
    5: "core",
    4: "strong",
    3: "adjacent",
    2: "weak",
    1: "out",
    0: "out",
}


def load_screenings(paths: DatasetPaths) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for record in iter_jsonl(paths.screenings_path):
        identifier = str(record.get("source_item_id") or "").strip()
        if identifier:
            output[identifier] = record
    return output


def _body_excerpt(text: str) -> str:
    cleaned = str(text or "").strip()
    if len(cleaned) <= MAX_SCREEN_BODY_CHARS:
        return cleaned
    return cleaned[:MAX_SCREEN_BODY_CHARS].rstrip() + "\n[...truncated]"


def _score_to_label(score: int) -> str:
    return SCREEN_LABELS.get(max(0, min(int(score), 5)), "out")


def build_screen_prompt(record: dict[str, Any], paths: DatasetPaths, niche: str) -> str:
    manifest = load_manifest(paths)
    body = _body_excerpt(str(record.get("body") or ""))

    return f"""You are screening source {manifest.item_label}s for niche relevance.

TARGET NICHE:
{niche}

Rate how relevant this {manifest.item_label} is to the target niche based only on the title/body shown here.

Return ONLY a JSON object with this exact shape:
{{
  "fit_score": 0,
  "confidence": 0,
  "reason": "",
  "topics": []
}}

Rules:
- fit_score is an integer 0-5.
- 5 = directly in the niche and highly promising.
- 4 = clearly in the niche and probably worth keeping.
- 3 = adjacent or possibly useful, but not a clear fit.
- 2 = weak connection.
- 1 = mostly off-topic.
- 0 = clearly irrelevant.
- confidence is an integer 1-5.
- reason must be one short sentence, under 25 words.
- topics is an array of 0-3 short kebab-case tags.
- Be conservative. If unclear, score lower rather than higher.

SOURCE ITEM:
ID: {record["id"]}
TITLE: {record.get("title", "")}
BODY:
{body}
"""


def parse_screen_result(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            payload = json.loads(text[start : end + 1])
        else:
            raise

    if not isinstance(payload, dict):
        raise ValueError("screen response was not a JSON object")

    fit_score = payload.get("fit_score", 0)
    try:
        fit_score = int(fit_score)
    except (TypeError, ValueError):
        fit_score = 0
    fit_score = max(0, min(fit_score, 5))

    confidence = payload.get("confidence", 1)
    try:
        confidence = int(confidence)
    except (TypeError, ValueError):
        confidence = 1
    confidence = max(1, min(confidence, 5))

    reason = str(payload.get("reason") or "").strip()
    if not reason:
        reason = "No reason provided."

    raw_topics = payload.get("topics", [])
    topics: list[str] = []
    if isinstance(raw_topics, list):
        for item in raw_topics:
            topic = str(item or "").strip().lower()
            if topic and topic not in topics:
                topics.append(topic)
            if len(topics) >= 3:
                break

    return {
        "fit_score": fit_score,
        "fit_label": _score_to_label(fit_score),
        "confidence": confidence,
        "reason": reason,
        "topics": topics,
    }


def screen_record(record: dict[str, Any], paths: DatasetPaths, niche: str) -> dict[str, Any]:
    from .bedrock import call_claude, get_screen_model

    raw = call_claude(
        build_screen_prompt(record, paths, niche),
        max_tokens=300,
        timeout=90.0,
        model_id=get_screen_model(),
    )
    parsed = parse_screen_result(raw)
    return {
        "source_item_id": str(record["id"]),
        **parsed,
    }


def build_screened_index(
    index: list[dict[str, Any]],
    screenings: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for item in index:
        identifier = str(item["id"])
        screening = screenings.get(identifier)
        merged = dict(item)
        if screening:
            merged["screen_fit_score"] = int(screening.get("fit_score", 0))
            merged["screen_fit_label"] = str(screening.get("fit_label") or _score_to_label(0))
            merged["screen_confidence"] = int(screening.get("confidence", 1))
            merged["screen_reason"] = str(screening.get("reason") or "")
            merged["screen_topics"] = list(screening.get("topics") or [])
        rows.append(merged)

    rows.sort(
        key=lambda item: (
            -int(item.get("screen_fit_score", -1)),
            -int(item.get("screen_confidence", 0)),
            -int(item.get("score", 0)),
        )
    )
    return rows


def _screen_summary(screenings: dict[str, dict[str, Any]]) -> str:
    if not screenings:
        return "No screenings yet."

    counts = {score: 0 for score in range(6)}
    for record in screenings.values():
        counts[max(0, min(int(record.get("fit_score", 0)), 5))] += 1

    ordered = [f"{score}={counts[score]}" for score in range(5, -1, -1)]
    return "Fit scores: " + ", ".join(ordered)


def run_screen(
    paths: DatasetPaths,
    *,
    niche: str | None,
    sample: int | None,
    budget_seconds: float | None,
    concurrency: int,
) -> None:
    if not paths.index_path.exists():
        raise SystemExit(f"Missing {paths.index_path}. Run an index step first.")

    manifest = load_manifest(paths)
    niche = (niche or manifest.screen_niche or "").strip()
    if not niche:
        raise SystemExit(
            "A niche description is required. Pass --niche once and it will be saved in the manifest."
        )

    if niche != (manifest.screen_niche or ""):
        manifest.screen_niche = niche
        save_manifest(paths, manifest)

    index = read_json(paths.index_path) or []
    screenings = load_screenings(paths)
    remaining = [item for item in index if str(item["id"]) not in screenings]

    print(f"Index: {len(index)} records total; {len(screenings)} already screened.", flush=True)
    if sample is not None:
        remaining = remaining[:sample]
        print(f"Sample mode: screening first {len(remaining)} remaining records.", flush=True)
    else:
        print(f"Remaining to screen: {len(remaining)}.", flush=True)

    if not remaining:
        write_json(paths.screened_index_path, build_screened_index(index, screenings))
        print("Nothing to do.", flush=True)
        print(_screen_summary(screenings), flush=True)
        return

    start = time.monotonic()
    processed = 0
    failures = 0
    write_lock = threading.Lock()

    def worker(record: dict[str, Any]):
        try:
            return ("ok", record, screen_record(record, paths, niche))
        except Exception as exc:
            return ("err", record, str(exc))

    print(f"Concurrency: {concurrency}.", flush=True)
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        in_flight = {}
        index_pos = 0

        def submit_more() -> None:
            nonlocal index_pos
            while index_pos < len(remaining) and len(in_flight) < concurrency:
                if budget_seconds is not None and (time.monotonic() - start) > budget_seconds:
                    return
                future = executor.submit(worker, remaining[index_pos])
                in_flight[future] = remaining[index_pos]
                index_pos += 1

        submit_more()
        while in_flight:
            done_futures = []
            for future in as_completed(list(in_flight.keys()), timeout=None):
                done_futures.append(future)
                break
            for future in done_futures:
                in_flight.pop(future, None)
                status, record, payload = future.result()
                if status == "err":
                    failures += 1
                    print(f"  ! {record['id']} (score {record['score']}): {payload}", flush=True)
                else:
                    with write_lock:
                        append_jsonl(paths.screenings_path, [payload])
                    screenings[payload["source_item_id"]] = payload
                    processed += 1
                    if processed % 10 == 0 or processed <= 5:
                        print(
                            f"  ...{processed}/{len(remaining)} screened "
                            f"({failures} failures, {time.monotonic() - start:.1f}s)",
                            flush=True,
                        )
            submit_more()
            if budget_seconds is not None and (time.monotonic() - start) > budget_seconds and not in_flight:
                print(f"Time budget hit ({time.monotonic() - start:.1f}s); stopping.", flush=True)
                break

    write_json(paths.screened_index_path, build_screened_index(index, screenings))

    elapsed = time.monotonic() - start
    print(
        f"\nThis run: {processed} screened, {failures} failures, {elapsed:.1f}s.",
        flush=True,
    )
    print(_screen_summary(screenings), flush=True)


def show_screen_status(paths: DatasetPaths) -> None:
    print(
        f"Screenings: {'yes' if paths.screenings_path.exists() else 'no'}  ({paths.screenings_path})"
    )
    if paths.screenings_path.exists():
        screenings = load_screenings(paths)
        print(f"  Screened records: {len(screenings)}")
        print(f"  Screening entries: {count_jsonl(paths.screenings_path)}")
        core = sum(1 for item in screenings.values() if int(item.get('fit_score', 0)) >= 4)
        maybe = sum(1 for item in screenings.values() if int(item.get('fit_score', 0)) == 3)
        print(f"  Strong fit (4-5): {core}")
        print(f"  Adjacent fit (3): {maybe}")
    print(
        f"Screened index: {'yes' if paths.screened_index_path.exists() else 'no'}  ({paths.screened_index_path})"
    )
