from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from sklearn.decomposition import PCA

from .io_utils import read_json, write_json
from .paths import DatasetPaths


def insight_key(text: str, item_id: str | None, supporting_text_id: str | None) -> str:
    digest = hashlib.sha1()
    digest.update(str(text or "").encode("utf-8"))
    digest.update(str(item_id or "").encode("utf-8"))
    digest.update(str(supporting_text_id or "").encode("utf-8"))
    return digest.hexdigest()[:16]


def normalize_coords(coords: np.ndarray) -> np.ndarray:
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    span = np.where(maxs - mins == 0, 1, maxs - mins)
    return (coords - mins) / span


def build_nodes(clusters: list[dict[str, Any]], coords: np.ndarray) -> list[dict[str, Any]]:
    nodes = []
    for cluster, (x, y) in zip(clusters, coords):
        nodes.append(
            {
                "id": str(cluster["cluster_id"]),
                "text": cluster["rep_text"],
                "theme": cluster.get("rep_theme") or "",
                "edge": cluster.get("rep_edge") or "medium",
                "tweetability": int(cluster.get("max_tweetability") or 0),
                "size": int(cluster.get("size") or 1),
                "x": round(float(x), 4),
                "y": round(float(y), 4),
            }
        )
    return nodes


def write_layout(paths: DatasetPaths, method: str, clusters: list[dict[str, Any]], coords: np.ndarray) -> None:
    normalized = normalize_coords(coords)
    payload = {"method": method, "nodes": build_nodes(clusters, normalized)}
    write_json(paths.mindmap_path, payload, indent=None)
    print(f"Wrote {paths.mindmap_path} ({method}, {len(payload['nodes'])} nodes)", flush=True)


def run_mindmap(paths: DatasetPaths) -> None:
    clusters = read_json(paths.clusters_path) or []
    if not clusters:
        raise SystemExit(f"Missing or empty {paths.clusters_path}")
    if not paths.embeddings_path.exists():
        raise SystemExit(f"Missing {paths.embeddings_path}. Run embed first.")

    bundle = np.load(paths.embeddings_path, allow_pickle=True)
    vectors_all = bundle["vecs"]
    key_to_index = {key: index for index, key in enumerate(bundle["keys"])}

    kept = []
    indices = []
    for cluster in clusters:
        key = insight_key(
            cluster["rep_text"],
            cluster.get("rep_source_item_id"),
            cluster.get("rep_source_supporting_text_id"),
        )
        index = key_to_index.get(key)
        if index is not None:
            kept.append(cluster)
            indices.append(index)

    if not kept:
        raise SystemExit("No cluster representatives matched an embedding vector.")

    vectors = vectors_all[indices].astype(np.float32)
    print(f"{len(kept)}/{len(clusters)} clusters matched to a vector", flush=True)

    if len(kept) == 1:
        coords = np.array([[0.5, 0.5]], dtype=np.float32)
        write_layout(paths, "single-point", kept, coords)
        return

    pca_components = min(50, vectors.shape[0], vectors.shape[1])
    reduced = PCA(n_components=pca_components, svd_solver="randomized", random_state=0).fit_transform(vectors)
    if pca_components == 1:
        pca_coords = np.column_stack([reduced[:, 0], np.zeros(len(kept), dtype=np.float32)])
    else:
        pca_coords = reduced[:, :2]
    write_layout(paths, "pca", kept, pca_coords)

    if len(kept) < 4:
        return

    from sklearn.manifold import TSNE

    perplexity = min(30, max(2, (len(kept) - 1) // 3))
    if perplexity >= len(kept):
        return

    print(f"Running t-SNE (perplexity={perplexity})...", flush=True)
    coords = TSNE(
        n_components=2,
        init="pca",
        perplexity=perplexity,
        learning_rate="auto",
        max_iter=750,
        method="barnes_hut",
        random_state=0,
    ).fit_transform(reduced)
    write_layout(paths, "tsne", kept, coords)
