from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans

from .bedrock import EMBED_DIMENSIONS, embed_text
from .io_utils import read_json, write_json
from .manifest import DatasetManifest, load_manifest
from .paths import DatasetPaths


MAX_BODY_CHARS = 2500
MAX_SUPPORTING_POSTS = 6
MAX_SUPPORTING_CHARS = 280


def truncate_text(text: str, limit: int, suffix: str = " [...]") -> str:
    value = str(text or "").strip()
    if len(value) <= limit:
        return value
    return value[:limit].rstrip() + suffix


def record_key(record: dict[str, Any]) -> str:
    return str(record["id"])


def build_record_embedding_text(record: dict[str, Any], manifest: DatasetManifest) -> str:
    title = str(record.get("title") or "").strip()
    body = truncate_text(record.get("body", ""), MAX_BODY_CHARS)
    supporting = sorted(
        record.get("supporting_texts", []),
        key=lambda item: -int(item.get("score", 0)),
    )[:MAX_SUPPORTING_POSTS]

    blocks = []
    for item in supporting:
        text = truncate_text(item.get("body", ""), MAX_SUPPORTING_CHARS)
        if not text:
            continue
        blocks.append(f"- {text}")

    lines = [
        f"DATASET: {manifest.dataset_description}",
        f"{manifest.item_label.upper()} TITLE: {title or '(untitled)'}",
        f"{manifest.item_label.upper()} BODY:",
        body or "(no body)",
    ]
    if blocks:
        lines.extend(
            [
                f"TOP {manifest.supporting_label.upper()}S:",
                "\n".join(blocks),
            ]
        )
    return "\n".join(lines)


def load_records(paths: DatasetPaths) -> list[dict[str, Any]]:
    if not paths.raw_path.exists():
        raise SystemExit(f"Missing {paths.raw_path}. Run finalize first.")
    records = read_json(paths.raw_path) or []
    if not isinstance(records, list) or not records:
        raise SystemExit(f"Missing or empty {paths.raw_path}")
    return records


def load_record_embedding_cache(paths: DatasetPaths) -> dict[str, np.ndarray]:
    if not paths.record_embeddings_path.exists():
        return {}
    bundle = np.load(paths.record_embeddings_path, allow_pickle=True)
    keys = [str(key) for key in bundle["keys"]]
    vectors = bundle["vecs"].astype(np.float32)
    return {key: vectors[index] for index, key in enumerate(keys)}


def save_record_embedding_cache(paths: DatasetPaths, cache: dict[str, np.ndarray]) -> None:
    keys = sorted(cache.keys())
    vectors = (
        np.stack([cache[key] for key in keys])
        if keys
        else np.zeros((0, EMBED_DIMENSIONS), dtype=np.float32)
    )
    np.savez_compressed(paths.record_embeddings_path, keys=np.array(keys), vecs=vectors)


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


def representative_score(record: dict[str, Any]) -> tuple[int, int, int]:
    support_count = max(int(record.get("support_count", 0)), len(record.get("supporting_texts", [])))
    return (
        support_count,
        int(record.get("score", 0)),
        len(str(record.get("body") or "")),
    )


def build_representative_selection(
    records: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    *,
    method: str,
    threshold: float | None,
    target_clusters: int | None,
) -> dict[str, Any]:
    record_by_id = {record_key(record): record for record in records}
    selected = []
    for cluster in clusters:
        representative_id = str(cluster["representative_id"])
        record = record_by_id.get(representative_id)
        if record is None:
            continue
        selected.append(
            {
                "id": representative_id,
                "cluster_id": int(cluster["cluster_id"]),
                "cluster_size": int(cluster["size"]),
                "score": int(record.get("score", 0)),
                "support_count": max(
                    int(record.get("support_count", 0)),
                    len(record.get("supporting_texts", [])),
                ),
                "title": str(record.get("title") or ""),
                "url": record.get("url"),
            }
        )

    return {
        "policy": {
            "description": "One representative record per raw semantic cluster, to distill a large corpus more cheaply.",
            "method": method,
            "threshold": threshold,
            "target_clusters": target_clusters,
            "sort": [
                "cluster size desc",
                "representative support_count desc",
                "representative source score desc",
            ],
        },
        "counts": {
            "records_total": len(records),
            "clusters_total": len(clusters),
            "selected_total": len(selected),
        },
        "ids": [row["id"] for row in selected],
        "selected": selected,
    }


def run_embed_records(
    paths: DatasetPaths,
    *,
    concurrency: int,
    budget_seconds: float | None,
) -> None:
    records = load_records(paths)
    manifest = load_manifest(paths)
    cache = load_record_embedding_cache(paths)
    todo = [record for record in records if record_key(record) not in cache]

    print(f"Records: {len(records)}; cached: {len(cache)}; to embed: {len(todo)}", flush=True)
    if not todo:
        print("Nothing to embed.", flush=True)
        return

    start = time.monotonic()
    done = 0
    failures = 0
    lock = threading.Lock()
    new_vectors: dict[str, np.ndarray] = {}

    def worker(record: dict[str, Any]):
        text = build_record_embedding_text(record, manifest)
        return record_key(record), embed_text(text)

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            in_flight = {}
            index = 0

            def submit_more() -> None:
                nonlocal index
                while index < len(todo) and len(in_flight) < concurrency:
                    if budget_seconds is not None and time.monotonic() - start > budget_seconds:
                        return
                    future = executor.submit(worker, todo[index])
                    in_flight[future] = todo[index]
                    index += 1

            submit_more()
            while in_flight:
                for future in as_completed(list(in_flight.keys())):
                    record = in_flight.pop(future, None)
                    try:
                        key, vector = future.result()
                        with lock:
                            new_vectors[key] = vector
                            done += 1
                        if done % 100 == 0 or done <= 5:
                            print(
                                f"  ...{done}/{len(todo)} raw records embedded ({time.monotonic() - start:.1f}s)",
                                flush=True,
                            )
                    except Exception as exc:
                        failures += 1
                        record_id = record_key(record) if record is not None else "unknown"
                        print(f"  ! raw embed failed for {record_id}: {exc}", flush=True)
                    break
                submit_more()
                if budget_seconds is not None and time.monotonic() - start > budget_seconds and not in_flight:
                    print(f"Time budget hit ({time.monotonic() - start:.1f}s); stopping.", flush=True)
                    break
    finally:
        cache.update(new_vectors)
        save_record_embedding_cache(paths, cache)

    print(f"Embedded {done} raw records (failures={failures}). Cache size: {len(cache)}.", flush=True)


def run_cluster_records(
    paths: DatasetPaths,
    *,
    threshold: float | None,
    target_clusters: int | None,
) -> None:
    if target_clusters is not None and target_clusters < 1:
        raise SystemExit("--target-clusters must be at least 1")
    if threshold is not None and threshold <= 0:
        raise SystemExit("--threshold must be greater than 0")
    if target_clusters is not None and threshold is not None:
        raise SystemExit("Use either --target-clusters or --threshold, not both.")

    records = load_records(paths)
    cache = load_record_embedding_cache(paths)
    ready = [record for record in records if record_key(record) in cache]
    missing = [record for record in records if record_key(record) not in cache]
    if missing:
        print(
            f"WARNING: {len(missing)} raw records are missing embeddings. Run embed-records first.",
            flush=True,
        )
    if not ready:
        raise SystemExit("No raw records have embeddings yet.")

    vectors = normalize_rows(np.stack([cache[record_key(record)] for record in ready]))
    method: str
    if target_clusters is not None:
        k = min(int(target_clusters), len(ready))
        if k == len(ready):
            labels = np.arange(len(ready), dtype=np.int32)
        elif k == 1:
            labels = np.zeros(len(ready), dtype=np.int32)
        else:
            print(f"Clustering {len(ready)} raw records into {k} target clusters...", flush=True)
            labels = KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(vectors)
        method = "kmeans"
    else:
        threshold = 0.32 if threshold is None else float(threshold)
        if len(ready) == 1:
            labels = np.array([0], dtype=np.int32)
        else:
            print(f"Clustering {len(ready)} raw records with threshold {threshold}...", flush=True)
            labels = AgglomerativeClustering(
                n_clusters=None,
                metric="cosine",
                linkage="average",
                distance_threshold=threshold,
            ).fit_predict(vectors)
        method = "agglomerative"

    groups: dict[int, list[dict[str, Any]]] = {}
    for record, label in zip(ready, labels):
        groups.setdefault(int(label), []).append(record)

    output = []
    for label, members in groups.items():
        representative = max(members, key=representative_score)
        output.append(
            {
                "cluster_id": int(label),
                "size": len(members),
                "representative_id": record_key(representative),
                "representative_score": int(representative.get("score", 0)),
                "representative_support_count": max(
                    int(representative.get("support_count", 0)),
                    len(representative.get("supporting_texts", [])),
                ),
                "representative_title": str(representative.get("title") or ""),
                "representative_url": representative.get("url"),
                "sample_titles": [
                    str(member.get("title") or "")
                    for member in sorted(members, key=representative_score, reverse=True)[:3]
                    if str(member.get("title") or "")
                ],
                "member_ids": [record_key(member) for member in members],
            }
        )

    output.sort(
        key=lambda item: (
            -int(item["size"]),
            -int(item["representative_support_count"]),
            -int(item["representative_score"]),
            str(item["representative_id"]),
        )
    )
    write_json(paths.record_clusters_path, output)

    selection_payload = build_representative_selection(
        ready,
        output,
        method=method,
        threshold=threshold if method == "agglomerative" else None,
        target_clusters=target_clusters if method == "kmeans" else None,
    )
    write_json(paths.record_cluster_selection_path, selection_payload)

    sizes = [int(item["size"]) for item in output]
    print(
        f"Wrote {len(output)} raw clusters to {paths.record_clusters_path}\n"
        f"  Cluster size: max={max(sizes)}, median={sorted(sizes)[len(sizes)//2]}, "
        f"singletons={sum(1 for size in sizes if size == 1)}\n"
        f"  Representative selection: {selection_payload['counts']['selected_total']} ids "
        f"-> {paths.record_cluster_selection_path}",
        flush=True,
    )


def show_record_cluster_status(paths: DatasetPaths) -> None:
    print(
        "Record embeddings: "
        f"{'yes' if paths.record_embeddings_path.exists() else 'no'}  ({paths.record_embeddings_path})"
    )
    print(
        "Record clusters: "
        f"{'yes' if paths.record_clusters_path.exists() else 'no'}  ({paths.record_clusters_path})"
    )
    if paths.record_clusters_path.exists():
        clusters = read_json(paths.record_clusters_path) or []
        print(f"  Raw clusters: {len(clusters)}")
    print(
        "Record rep selection: "
        f"{'yes' if paths.record_cluster_selection_path.exists() else 'no'}  ({paths.record_cluster_selection_path})"
    )
    if paths.record_cluster_selection_path.exists():
        payload = read_json(paths.record_cluster_selection_path) or {}
        counts = payload.get("counts") or {}
        print(f"  Representative ids: {int(counts.get('selected_total', 0))}")
