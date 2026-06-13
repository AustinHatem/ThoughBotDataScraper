from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans

from .io_utils import read_json, write_json
from .layout import insight_key
from .paths import DatasetPaths


NEIGHBOR_COUNT = 12


def default_prefix(dataset: str) -> str:
    return dataset.replace("-", "_")


def choose_group_count(node_count: int) -> int:
    if node_count <= 1:
        return 1
    if node_count >= 2000:
        return 18
    if node_count >= 300:
        return 10
    return min(node_count, 8)


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


def build_record_lookups(
    records: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    by_id: dict[str, dict[str, Any]] = {}
    supporting: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        record_id = str(record["id"])
        by_id[record_id] = record
        for item in record.get("supporting_texts", []):
            supporting[(record_id, str(item["id"]))] = item
    return by_id, supporting


def resolve_source_url(
    record: dict[str, Any] | None,
    supporting_item: dict[str, Any] | None,
) -> str | None:
    if supporting_item:
        explicit = supporting_item.get("url")
        if explicit:
            return str(explicit)
        username = supporting_item.get("extra", {}).get("username")
        supporting_id = supporting_item.get("id")
        if username and supporting_id:
            return f"https://x.com/{username}/status/{supporting_id}"
    if record:
        explicit = record.get("url")
        if explicit:
            return str(explicit)
    return None


def group_label(nodes: list[dict[str, Any]]) -> str:
    themes = Counter(node.get("theme") for node in nodes if node.get("theme"))
    if not themes:
        return "misc"
    labels = [theme for theme, _ in themes.most_common(2)]
    return " / ".join(labels)


def load_rep_vectors(paths: DatasetPaths, clusters: list[dict[str, Any]]) -> np.ndarray:
    if not paths.embeddings_path.exists():
        raise SystemExit(f"Missing {paths.embeddings_path}. Run embed first.")

    bundle = np.load(paths.embeddings_path, allow_pickle=True)
    key_to_index = {str(key): index for index, key in enumerate(bundle["keys"])}
    vectors_all = bundle["vecs"].astype(np.float32)

    vectors: list[np.ndarray] = []
    missing: list[str] = []
    for cluster in clusters:
        key = insight_key(
            cluster["rep_text"],
            cluster.get("rep_source_item_id"),
            cluster.get("rep_source_supporting_text_id"),
        )
        index = key_to_index.get(key)
        if index is None:
            missing.append(str(cluster["cluster_id"]))
            continue
        vectors.append(vectors_all[index])

    if missing:
        preview = ", ".join(missing[:10])
        raise SystemExit(f"Missing embeddings for {len(missing)} cluster reps: {preview}")
    if not vectors:
        raise SystemExit("No cluster representative vectors found.")
    return normalize_rows(np.stack(vectors))


def build_group_metadata(nodes: list[dict[str, Any]], labels: np.ndarray) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for node, label in zip(nodes, labels):
        group_id = int(label)
        node["group"] = group_id
        grouped.setdefault(group_id, []).append(node)

    groups = []
    for group_id, members in grouped.items():
        groups.append(
            {
                "id": group_id,
                "label": group_label(members),
                "count": len(members),
            }
        )
    groups.sort(key=lambda item: (-item["count"], item["id"]))
    return groups


def assign_neighbors(nodes: list[dict[str, Any]], vectors: np.ndarray) -> None:
    if len(nodes) <= 1:
        for node in nodes:
            node["nbrs"] = []
        return

    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, -np.inf)
    count = min(NEIGHBOR_COUNT, len(nodes) - 1)
    for index, node in enumerate(nodes):
        row = similarity[index]
        neighbor_idx = np.argpartition(row, -count)[-count:]
        neighbor_idx = neighbor_idx[np.argsort(row[neighbor_idx])[::-1]]
        node["nbrs"] = [nodes[int(neighbor)]["id"] for neighbor in neighbor_idx]


def run_export_thoughtbot(
    paths: DatasetPaths,
    *,
    app_dir: str,
    prefix: str | None,
    group_count: int | None,
) -> None:
    clusters = read_json(paths.clusters_path) or []
    map_payload = read_json(paths.mindmap_path) or {}
    records = read_json(paths.raw_path) or []

    if not clusters:
        raise SystemExit(f"Missing or empty {paths.clusters_path}")
    if not map_payload.get("nodes"):
        raise SystemExit(f"Missing or empty {paths.mindmap_path}")
    if not records:
        raise SystemExit(f"Missing or empty {paths.raw_path}")

    prefix = prefix or default_prefix(paths.dataset)
    app_root = Path(app_dir).expanduser().resolve()
    public_dir = app_root / "public"
    vectors_dir = app_root / "vectors"
    public_dir.mkdir(parents=True, exist_ok=True)
    vectors_dir.mkdir(parents=True, exist_ok=True)

    record_by_id, supporting_lookup = build_record_lookups(records)
    coords_by_id = {str(node["id"]): node for node in map_payload["nodes"]}

    insights = []
    nodes = []
    for cluster in clusters:
        node_id = str(cluster["cluster_id"])
        coords = coords_by_id.get(node_id)
        if coords is None:
            raise SystemExit(f"Missing coordinates for cluster {node_id}")

        post_id = cluster.get("rep_source_item_id")
        comment_id = cluster.get("rep_source_supporting_text_id")
        post_key = str(post_id) if post_id is not None else None
        comment_key = str(comment_id) if comment_id is not None else None
        record = record_by_id.get(post_key) if post_key else None
        supporting_item = (
            supporting_lookup.get((post_key, comment_key))
            if post_key is not None and comment_key is not None
            else None
        )

        insights.append(
            {
                "id": node_id,
                "text": cluster["rep_text"],
                "theme": cluster.get("rep_theme") or "",
                "edge": cluster.get("rep_edge") or "medium",
                "tweetability": int(
                    cluster.get("max_tweetability")
                    or cluster.get("rep_tweetability")
                    or 0
                ),
                "size": int(cluster.get("size") or 1),
                "sourcePostId": post_key,
                "variants": cluster.get("variants", []),
            }
        )
        nodes.append(
            {
                "id": node_id,
                "text": cluster["rep_text"],
                "theme": cluster.get("rep_theme") or "",
                "edge": cluster.get("rep_edge") or "medium",
                "tweetability": int(
                    cluster.get("max_tweetability")
                    or cluster.get("rep_tweetability")
                    or 0
                ),
                "size": int(cluster.get("size") or 1),
                "engagement": int(
                    cluster.get("max_source_score")
                    or cluster.get("rep_source_score")
                    or 0
                ),
                "postId": post_key,
                "commentId": comment_key,
                "sourceUrl": resolve_source_url(record, supporting_item),
                "x": coords["x"],
                "y": coords["y"],
            }
        )

    vectors = load_rep_vectors(paths, clusters)
    k = min(len(nodes), group_count or choose_group_count(len(nodes)))
    labels = (
        np.zeros(len(nodes), dtype=np.int32)
        if k == 1
        else KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(vectors)
    )
    groups = build_group_metadata(nodes, labels)
    assign_neighbors(nodes, vectors)

    insights_path = public_dir / f"{prefix}_insights.json"
    mindmap_path = public_dir / f"{prefix}_mindmap.json"
    records_path = public_dir / f"{prefix}_records.json"
    vector_meta_path = vectors_dir / f"{prefix}_node_vectors_meta.json"
    vector_bin_path = vectors_dir / f"{prefix}_node_vectors.bin"

    write_json(insights_path, insights, indent=None)
    write_json(
        mindmap_path,
        {
            "method": map_payload.get("method", "tsne"),
            "groups": groups,
            "nodes": nodes,
        },
        indent=None,
    )
    write_json(
        vector_meta_path,
        {
            "ids": [node["id"] for node in nodes],
            "dim": int(vectors.shape[1]),
            "count": len(nodes),
        },
        indent=None,
    )
    vector_bin_path.write_bytes(vectors.astype(np.float32).tobytes())

    # Export a compact source-record lookup keyed by post id, including only
    # records that are referenced as the rep source of some cluster. This is
    # what the web app uses to enrich the "Brainstorm from this" prompt with
    # the full thread context (title + body + top supporting replies).
    referenced_ids = {
        str(cluster["rep_source_item_id"])
        for cluster in clusters
        if cluster.get("rep_source_item_id") is not None
    }
    MAX_BODY_CHARS = 4000
    MAX_SUPPORTING = 10
    MAX_SUPPORTING_CHARS = 400
    records_payload: dict[str, dict[str, Any]] = {}
    for record_id, record in record_by_id.items():
        if record_id not in referenced_ids:
            continue
        body = str(record.get("body", "") or "")
        if len(body) > MAX_BODY_CHARS:
            body = body[:MAX_BODY_CHARS].rstrip() + " […]"
        supporting = []
        for item in sorted(
            record.get("supporting_texts", []) or [],
            key=lambda s: -int(s.get("score", 0) or 0),
        )[:MAX_SUPPORTING]:
            text = str(item.get("body", "") or "")
            if len(text) > MAX_SUPPORTING_CHARS:
                text = text[:MAX_SUPPORTING_CHARS].rstrip() + " […]"
            supporting.append(
                {
                    "id": str(item.get("id", "")),
                    "text": text,
                    "score": int(item.get("score", 0) or 0),
                }
            )
        records_payload[record_id] = {
            "title": str(record.get("title", "") or ""),
            "body": body,
            "url": record.get("url") or None,
            "supporting": supporting,
        }
    write_json(records_path, records_payload, indent=None)

    print(f"Wrote {insights_path}", flush=True)
    print(f"Wrote {mindmap_path}", flush=True)
    print(f"Wrote {records_path}", flush=True)
    print(f"Wrote {vector_meta_path}", flush=True)
    print(f"Wrote {vector_bin_path}", flush=True)
    print(
        f"Exported {len(insights)} nodes from {paths.dataset} "
        f"with {len(groups)} display groups, {len(records_payload)} source records.",
        flush=True,
    )
