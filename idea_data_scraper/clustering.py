from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from .bedrock import EMBED_DIMENSIONS, embed_text
from .io_utils import iter_jsonl, write_json
from .paths import DatasetPaths


def insight_key(insight: dict[str, Any]) -> str:
    digest = hashlib.sha1()
    digest.update(insight["text"].encode("utf-8"))
    digest.update(str(insight.get("source_item_id", "")).encode("utf-8"))
    digest.update(str(insight.get("source_supporting_text_id") or "").encode("utf-8"))
    return digest.hexdigest()[:16]


def load_insights(paths: DatasetPaths) -> list[dict[str, Any]]:
    if not paths.insights_path.exists():
        raise SystemExit(f"Missing {paths.insights_path}")
    output = []
    for record in iter_jsonl(paths.insights_path):
        record["_key"] = insight_key(record)
        output.append(record)
    return output


def load_embedding_cache(paths: DatasetPaths) -> dict[str, np.ndarray]:
    if not paths.embeddings_path.exists():
        return {}
    bundle = np.load(paths.embeddings_path, allow_pickle=True)
    keys = list(bundle["keys"])
    vectors = bundle["vecs"]
    return {key: vectors[index] for index, key in enumerate(keys)}


def save_embedding_cache(paths: DatasetPaths, cache: dict[str, np.ndarray]) -> None:
    keys = sorted(cache.keys())
    vectors = (
        np.stack([cache[key] for key in keys])
        if keys
        else np.zeros((0, EMBED_DIMENSIONS), dtype=np.float32)
    )
    np.savez_compressed(paths.embeddings_path, keys=np.array(keys), vecs=vectors)


def run_embed(paths: DatasetPaths, *, concurrency: int, budget_seconds: float | None) -> None:
    insights = load_insights(paths)
    cache = load_embedding_cache(paths)
    todo = [insight for insight in insights if insight["_key"] not in cache]

    print(f"Insights: {len(insights)}; cached: {len(cache)}; to embed: {len(todo)}", flush=True)
    if not todo:
        print("Nothing to embed.", flush=True)
        return

    lock = threading.Lock()
    start = time.monotonic()
    done = 0
    failures = 0
    new_vectors: dict[str, np.ndarray] = {}

    def worker(insight: dict[str, Any]):
        return insight["_key"], embed_text(insight["text"])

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
                    in_flight.pop(future, None)
                    try:
                        key, vector = future.result()
                        with lock:
                            new_vectors[key] = vector
                            done += 1
                        if done % 200 == 0:
                            print(
                                f"  ...{done}/{len(todo)} embedded ({time.monotonic() - start:.1f}s)",
                                flush=True,
                            )
                    except Exception as exc:
                        failures += 1
                        print(f"  ! embedding failed: {exc}", flush=True)
                    break
                submit_more()
                if budget_seconds is not None and time.monotonic() - start > budget_seconds and not in_flight:
                    print(f"Time budget hit ({time.monotonic() - start:.1f}s); stopping.", flush=True)
                    break
    finally:
        cache.update(new_vectors)
        save_embedding_cache(paths, cache)

    print(f"Embedded {done} new (failures={failures}). Cache size: {len(cache)}.", flush=True)


def run_cluster(paths: DatasetPaths, *, threshold: float) -> None:
    insights = load_insights(paths)
    cache = load_embedding_cache(paths)
    missing = [insight for insight in insights if insight["_key"] not in cache]
    if missing:
        print(f"WARNING: {len(missing)} insights are missing embeddings. Run embed first.", flush=True)

    ready = [insight for insight in insights if insight["_key"] in cache]
    if not ready:
        raise SystemExit("No insights have embeddings yet.")
    if len(ready) == 1:
        only = ready[0]
        output = [
            {
                "cluster_id": 0,
                "size": 1,
                "rep_text": only["text"],
                "rep_theme": only.get("theme"),
                "rep_edge": only.get("edge"),
                "rep_tweetability": only.get("tweetability"),
                "rep_source_item_id": only.get("source_item_id"),
                "rep_source_supporting_text_id": only.get("source_supporting_text_id"),
                "rep_source_score": only.get("source_score"),
                "max_tweetability": int(only.get("tweetability", 0)),
                "max_source_score": int(only.get("source_score", 0)),
                "themes": [[only.get("theme", ""), 1]],
                "variants": [],
            }
        ]
        write_json(paths.clusters_path, output)
        print(f"Wrote 1 cluster to {paths.clusters_path}", flush=True)
        return

    vectors = np.stack([cache[insight["_key"]] for insight in ready])
    print(f"Clustering {len(ready)} insights with threshold {threshold}...", flush=True)

    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=threshold,
    )
    labels = clustering.fit_predict(vectors)
    print(f"Found {labels.max() + 1} clusters.", flush=True)

    groups: dict[int, list[dict[str, Any]]] = {}
    for insight, label in zip(ready, labels):
        groups.setdefault(int(label), []).append(insight)

    def representative_score(insight: dict[str, Any]) -> tuple[int, int, int]:
        return (
            int(insight.get("tweetability", 0)),
            int(insight.get("source_score", 0)),
            -len(insight.get("text", "")),
        )

    output = []
    for label, members in groups.items():
        representative = max(members, key=representative_score)
        themes: dict[str, int] = {}
        for member in members:
            theme = member.get("theme", "")
            themes[theme] = themes.get(theme, 0) + 1
        top_themes = sorted(themes.items(), key=lambda pair: -pair[1])[:3]
        output.append(
            {
                "cluster_id": label,
                "size": len(members),
                "rep_text": representative["text"],
                "rep_theme": representative.get("theme"),
                "rep_edge": representative.get("edge"),
                "rep_tweetability": representative.get("tweetability"),
                "rep_source_item_id": representative.get("source_item_id"),
                "rep_source_supporting_text_id": representative.get("source_supporting_text_id"),
                "rep_source_score": representative.get("source_score"),
                "max_tweetability": max(int(member.get("tweetability", 0)) for member in members),
                "max_source_score": max(int(member.get("source_score", 0)) for member in members),
                "themes": top_themes,
                "variants": [
                    member["text"] for member in members if member["_key"] != representative["_key"]
                ][:5],
            }
        )

    output.sort(key=lambda item: (-item["size"], -item["max_tweetability"], -item["max_source_score"]))
    write_json(paths.clusters_path, output)
    sizes = [item["size"] for item in output]
    print(
        f"Wrote {len(output)} clusters to {paths.clusters_path}\n"
        f"  Cluster size: max={max(sizes)}, median={sorted(sizes)[len(sizes)//2]}, "
        f"singletons={sum(1 for size in sizes if size == 1)}",
        flush=True,
    )
