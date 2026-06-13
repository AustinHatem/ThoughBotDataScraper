from __future__ import annotations

import json
import time
from typing import Any

from .io_utils import append_jsonl, count_jsonl, iter_jsonl, read_json, write_json
from .manifest import DatasetManifest, load_manifest, save_manifest
from .normalize import normalize_record
from .paths import DatasetPaths
from .sources import load_sources
from .sources.base import BaseSource


def load_done_ids(paths: DatasetPaths) -> set[str]:
    done = set()
    for record in iter_jsonl(paths.raw_jsonl_path):
        identifier = record.get("id")
        if identifier:
            done.add(str(identifier))
    return done


def _build_manifest(source: BaseSource, paths: DatasetPaths) -> DatasetManifest:
    try:
        manifest = load_manifest(paths)
        manifest.source_name = source.name
        manifest.source_config = source.to_config()
        if not manifest.dataset_description:
            manifest.dataset_description = source.default_dataset_description()
        if not manifest.item_label:
            manifest.item_label = source.default_item_label()
        if not manifest.supporting_label:
            manifest.supporting_label = source.default_supporting_label()
        if not manifest.output_goal:
            manifest.output_goal = source.default_output_goal()
        if not manifest.voice_context:
            manifest.voice_context = source.default_voice_context()
        return manifest
    except FileNotFoundError:
        return DatasetManifest(
            dataset=paths.dataset,
            source_name=source.name,
            source_config=source.to_config(),
            dataset_description=source.default_dataset_description(),
            item_label=source.default_item_label(),
            supporting_label=source.default_supporting_label(),
            output_goal=source.default_output_goal(),
            voice_context=source.default_voice_context(),
        )


def run_index(source: BaseSource, paths: DatasetPaths) -> None:
    paths.ensure_root()
    raw_records = source.build_index()
    seen: dict[str, dict[str, Any]] = {}
    for record in raw_records:
        normalized = normalize_record(
            record,
            source_name=source.name,
            dataset=paths.dataset,
            include_supporting=False,
        )
        seen[normalized["id"]] = normalized

    records = sorted(seen.values(), key=lambda item: -item["score"])
    write_json(paths.index_path, records)
    save_manifest(paths, _build_manifest(source, paths))
    print(f"Indexed {len(records)} records -> {paths.index_path}", flush=True)


def _instantiate_source(paths: DatasetPaths) -> BaseSource:
    manifest = load_manifest(paths)
    registry = load_sources()
    if manifest.source_name not in registry:
        raise SystemExit(
            f"Unknown source {manifest.source_name!r} in {paths.manifest_path}. "
            f"Available sources: {', '.join(sorted(registry))}"
        )
    source_cls = registry[manifest.source_name]
    return source_cls.from_config(paths.dataset, manifest.source_config)


def run_fetch(
    paths: DatasetPaths,
    budget_seconds: float | None,
    *,
    min_fit_score: int | None = None,
    screened_only: bool = False,
    selection_file: str | None = None,
    use_ideation_selection: bool = False,
) -> None:
    if not paths.index_path.exists():
        raise SystemExit(f"Missing {paths.index_path}. Run an index step first.")
    if budget_seconds is None:
        raise SystemExit("--budget-seconds is required for fetch")

    index = read_json(paths.index_path) or []
    if paths.screenings_path.exists():
        from .screening import load_screenings

        screenings = load_screenings(paths)
    else:
        screenings = {}
    if selection_file and use_ideation_selection:
        raise SystemExit("Use either --selection-file or --use-ideation-selection, not both.")
    if use_ideation_selection:
        selection_file = str(paths.ideation_keep_path)

    selected_ids: set[str] | None = None
    if selection_file is not None:
        from .selection import load_selection_ids

        selected_ids = load_selection_ids(selection_file)
    filtered = index
    skipped_not_selected = 0
    skipped_unscreened = 0
    skipped_low_fit = 0

    if screened_only or min_fit_score is not None or selected_ids is not None:
        filtered = []
        for item in index:
            item_id = str(item["id"])
            if selected_ids is not None and item_id not in selected_ids:
                skipped_not_selected += 1
                continue
            screening = screenings.get(item_id)
            if (screened_only or min_fit_score is not None) and screening is None:
                skipped_unscreened += 1
                continue
            if min_fit_score is not None and int(screening.get("fit_score", 0)) < min_fit_score:
                skipped_low_fit += 1
                continue
            filtered.append(item)
        filtered.sort(
            key=lambda item: (
                -int(screenings.get(str(item["id"]), {}).get("fit_score", 0)),
                -int(screenings.get(str(item["id"]), {}).get("confidence", 0)),
                -int(item.get("score", 0)),
            )
        )

    done = load_done_ids(paths)
    remaining = [item for item in filtered if item["id"] not in done]

    print(
        f"Index has {len(index)} records; fetch pool has {len(filtered)}; "
        f"{len(done)} already fetched; {len(remaining)} remaining.",
        flush=True,
    )
    if screened_only or min_fit_score is not None or selected_ids is not None:
        print(
            f"  Filtered out {skipped_not_selected} not in selection, "
            f"{skipped_unscreened} unscreened, and {skipped_low_fit} low-fit records.",
            flush=True,
        )
    if not remaining:
        print("Nothing to do.", flush=True)
        return

    source = _instantiate_source(paths)
    start = time.monotonic()
    processed = 0
    support_total = 0

    for meta in remaining:
        elapsed = time.monotonic() - start
        if elapsed > budget_seconds:
            print(f"Time budget hit ({elapsed:.1f}s); stopping. Re-run to continue.", flush=True)
            break

        try:
            fetched = source.fetch_record(meta)
            merged = dict(meta)
            merged.update(fetched)
            normalized = normalize_record(
                merged,
                source_name=source.name,
                dataset=paths.dataset,
                include_supporting=True,
            )
            if normalized["id"] != meta["id"]:
                raise ValueError(
                    f"Fetched id {normalized['id']} did not match indexed id {meta['id']}"
                )
        except Exception as exc:
            print(f"  ! {meta['id']}: {exc}", flush=True)
            continue

        append_jsonl(paths.raw_jsonl_path, [normalized])
        processed += 1
        support_total += len(normalized.get("supporting_texts", []))
        if processed % 5 == 0:
            print(
                f"  ...{processed} records done this run ({support_total} supporting texts kept)",
                flush=True,
            )

    elapsed = time.monotonic() - start
    print(
        f"\nThis run: {processed} records, {support_total} supporting texts, {elapsed:.1f}s.",
        flush=True,
    )
    print(f"Total progress: {len(load_done_ids(paths))}/{len(index)} records.", flush=True)


def run_finalize(paths: DatasetPaths) -> None:
    if not paths.raw_jsonl_path.exists():
        raise SystemExit(f"Missing {paths.raw_jsonl_path}.")
    records = list(iter_jsonl(paths.raw_jsonl_path))
    records.sort(key=lambda item: -item.get("score", 0))
    write_json(paths.raw_path, records)
    support_total = sum(len(item.get("supporting_texts", [])) for item in records)
    print(
        f"Wrote {len(records)} records ({support_total} supporting texts) -> {paths.raw_path}",
        flush=True,
    )


def run_status(paths: DatasetPaths) -> None:
    print(f"Dataset: {paths.dataset}")
    print(f"Manifest: {'yes' if paths.manifest_path.exists() else 'no'}  ({paths.manifest_path})")
    if paths.manifest_path.exists():
        manifest = load_manifest(paths)
        print(f"  Source: {manifest.source_name}")
        if manifest.screen_niche:
            print(f"  Screen niche: {manifest.screen_niche}")
    print(f"Index: {'yes' if paths.index_path.exists() else 'no'}  ({paths.index_path})")
    if paths.index_path.exists():
        print(f"  Indexed records: {len(read_json(paths.index_path) or [])}")
    from .screening import show_screen_status

    show_screen_status(paths)
    from .selection import show_selection_status

    show_selection_status(paths)

    print(f"Raw JSONL: {'yes' if paths.raw_jsonl_path.exists() else 'no'}  ({paths.raw_jsonl_path})")
    if paths.raw_jsonl_path.exists():
        print(f"  Fetched full records: {len(load_done_ids(paths))}")

    print(f"Raw JSON: {'yes' if paths.raw_path.exists() else 'no'}  ({paths.raw_path})")
    from .record_clustering import show_record_cluster_status

    show_record_cluster_status(paths)
    print(f"Insights: {'yes' if paths.insights_path.exists() else 'no'}  ({paths.insights_path})")
    if paths.insights_path.exists():
        unique_items = set()
        for item in iter_jsonl(paths.insights_path):
            if item.get("source_item_id"):
                unique_items.add(item["source_item_id"])
        print(f"  Insights extracted: {count_jsonl(paths.insights_path)}")
        print(f"  Source items distilled: {len(unique_items)}")

    print(
        f"Embeddings: {'yes' if paths.embeddings_path.exists() else 'no'}  ({paths.embeddings_path})"
    )
    print(
        f"Clusters: {'yes' if paths.clusters_path.exists() else 'no'}  ({paths.clusters_path})"
    )
    if paths.clusters_path.exists():
        clusters = read_json(paths.clusters_path) or []
        print(f"  Clusters: {len(clusters)}")

    print(f"Mindmap: {'yes' if paths.mindmap_path.exists() else 'no'}  ({paths.mindmap_path})")
    if paths.mindmap_path.exists():
        payload = read_json(paths.mindmap_path) or {}
        print(f"  Nodes: {len(payload.get('nodes', []))}")
