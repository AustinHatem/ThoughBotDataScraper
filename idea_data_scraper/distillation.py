from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from .bedrock import call_claude
from .io_utils import count_jsonl, iter_jsonl, read_json
from .manifest import load_manifest, save_manifest
from .paths import DatasetPaths


MAX_SUPPORTING_PER_RECORD = 25
MAX_BODY_CHARS = 6000
MAX_SUPPORTING_CHARS = 1500


def load_done_item_ids(paths: DatasetPaths) -> set[str]:
    done = set()
    for record in iter_jsonl(paths.insights_path):
        identifier = record.get("source_item_id")
        if identifier:
            done.add(str(identifier))
    return done


def _tokenize_label(label: str) -> str:
    return label.upper().replace(" ", "_")


def build_prompt(record: dict[str, Any], paths: DatasetPaths) -> str:
    manifest = load_manifest(paths)
    body = record.get("body", "")
    if len(body) > MAX_BODY_CHARS:
        body = body[:MAX_BODY_CHARS] + "\n[...body truncated]"

    supporting_items = sorted(
        record.get("supporting_texts", []),
        key=lambda item: -item.get("score", 0),
    )[:MAX_SUPPORTING_PER_RECORD]

    blocks = []
    for item in supporting_items:
        text = item["body"]
        if len(text) > MAX_SUPPORTING_CHARS:
            text = text[:MAX_SUPPORTING_CHARS] + " [...]"
        blocks.append(
            f"[{_tokenize_label(manifest.supporting_label)} id={item['id']} score={item['score']}]\n{text}"
        )

    supporting_block = "\n\n".join(blocks) if blocks else "(no qualifying supporting texts)"
    item_token = _tokenize_label(manifest.item_label)

    return f"""You are mining {manifest.dataset_description} for atomic, tweet-sized insights.

GOAL: {manifest.output_goal}

Voice context: {manifest.voice_context}

OUTPUT: a JSON array. 3-7 insights per {manifest.item_label} is typical; if a source item is thin return fewer, if rich return more (up to ~12). Each insight object:
  - "text": the insight, as a single standalone sentence (15-45 words). It must make sense without the original source context.
  - "theme": one short kebab-case tag.
  - "edge": "low" (uncontroversial), "medium" (spicy), or "high" (likely to draw heat).
  - "tweetability": integer 1-5. 5 = instantly reusable, specific, and hooky. 1 = generic.
  - "source_supporting_text_id": the {manifest.supporting_label} id if the insight came from a {manifest.supporting_label}; otherwise null if it came from the main {manifest.item_label}.

Focus on atomic observations, claims, anecdotes, or sharp takeaways. One idea per insight. Do not summarize the entire source item.

Return ONLY the JSON array. No prose before or after.

SOURCE ITEM:
[{item_token} id={record['id']} score={record.get('score', 0)}]
TITLE: {record.get('title', '')}
BODY:
{body}

[TOP {_tokenize_label(manifest.supporting_label)}S]
{supporting_block}
"""


def parse_insights(raw: str) -> list[dict[str, Any]]:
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
        start, end = text.find("["), text.rfind("]")
        if start >= 0 and end > start:
            payload = json.loads(text[start : end + 1])
        else:
            raise

    if not isinstance(payload, list):
        raise ValueError("response was not a JSON array")
    return payload


def distill_record(record: dict[str, Any], paths: DatasetPaths) -> list[dict[str, Any]]:
    raw = call_claude(build_prompt(record, paths))
    parsed = parse_insights(raw)
    insights = []
    for insight in parsed:
        if not isinstance(insight, dict) or "text" not in insight:
            continue
        if "source_supporting_text_id" not in insight and "source_comment_id" in insight:
            insight["source_supporting_text_id"] = insight.pop("source_comment_id")
        insight["source_item_id"] = record["id"]
        insight["source_score"] = record.get("score", 0)
        insight.setdefault("source_supporting_text_id", None)
        insights.append(insight)
    return insights


def run_distill(
    paths: DatasetPaths,
    *,
    sample: int | None,
    budget_seconds: float | None,
    concurrency: int,
    selection_file: str | None,
    use_record_cluster_selection: bool,
    dataset_description: str | None,
    voice_context: str | None,
    output_goal: str | None,
    item_label: str | None,
    supporting_label: str | None,
) -> None:
    if not paths.raw_path.exists():
        raise SystemExit(f"Missing {paths.raw_path}. Run finalize first.")

    manifest = load_manifest(paths)
    if dataset_description:
        manifest.dataset_description = dataset_description.strip()
    if voice_context:
        manifest.voice_context = voice_context.strip()
    if output_goal:
        manifest.output_goal = output_goal.strip()
    if item_label:
        manifest.item_label = item_label.strip()
    if supporting_label:
        manifest.supporting_label = supporting_label.strip()
    save_manifest(paths, manifest)

    if selection_file and use_record_cluster_selection:
        raise SystemExit("Use either --selection-file or --use-record-cluster-selection, not both.")
    if use_record_cluster_selection:
        selection_file = str(paths.record_cluster_selection_path)

    records = read_json(paths.raw_path) or []
    filtered_out = 0
    if selection_file is not None:
        from .selection import load_selection_ids

        selected_ids = load_selection_ids(selection_file)
        filtered = []
        for record in records:
            if str(record["id"]) in selected_ids:
                filtered.append(record)
            else:
                filtered_out += 1
        records = filtered

    done = load_done_item_ids(paths)
    remaining = [record for record in records if record["id"] not in done]

    print(f"Records: {len(records)} total, {len(done)} done, {len(remaining)} to go.", flush=True)
    if selection_file is not None:
        print(f"  Filtered out {filtered_out} raw records not in {selection_file}.", flush=True)
    if sample is not None:
        remaining = remaining[:sample]
        print(f"Sample mode: processing first {len(remaining)} records.", flush=True)

    if not remaining:
        print("Nothing to do.", flush=True)
        return

    start = time.monotonic()
    processed = 0
    insight_total = 0
    failures = 0
    write_lock = threading.Lock()

    def worker(record: dict[str, Any]):
        try:
            return ("ok", record, distill_record(record, paths))
        except Exception as exc:
            return ("err", record, str(exc))

    print(f"Concurrency: {concurrency}.", flush=True)
    with paths.insights_path.open("a", encoding="utf-8") as out_file:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            in_flight = {}
            index = 0

            def submit_more() -> None:
                nonlocal index
                while index < len(remaining) and len(in_flight) < concurrency:
                    if budget_seconds is not None and (time.monotonic() - start) > budget_seconds:
                        return
                    future = executor.submit(worker, remaining[index])
                    in_flight[future] = remaining[index]
                    index += 1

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
                        insights = payload
                        with write_lock:
                            for insight in insights:
                                out_file.write(json.dumps(insight, ensure_ascii=False) + "\n")
                            out_file.flush()
                        processed += 1
                        insight_total += len(insights)
                        if processed % 5 == 0 or processed <= 5:
                            print(
                                f"  ...{processed}/{len(remaining)} records "
                                f"({insight_total} insights, {failures} failures, "
                                f"{time.monotonic() - start:.1f}s)",
                                flush=True,
                            )
                submit_more()
                if budget_seconds is not None and (time.monotonic() - start) > budget_seconds and not in_flight:
                    print(f"Time budget hit ({time.monotonic() - start:.1f}s); stopping.", flush=True)
                    break

    elapsed = time.monotonic() - start
    print(
        f"\nThis run: {processed} records, {insight_total} insights, {failures} failures, {elapsed:.1f}s.",
        flush=True,
    )


def show_distill_status(paths: DatasetPaths) -> None:
    print(f"Insights file: {'yes' if paths.insights_path.exists() else 'no'}  ({paths.insights_path})")
    if paths.insights_path.exists():
        done = load_done_item_ids(paths)
        count = count_jsonl(paths.insights_path)
        print(f"  Source items distilled: {len(done)}")
        print(f"  Insights extracted: {count}")
        if done:
            print(f"  Avg insights/item: {count / len(done):.1f}")
