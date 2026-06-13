from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"


def normalize_dataset_slug(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", raw.strip().lower())
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    if not slug:
        raise ValueError("dataset slug cannot be empty")
    return slug


@dataclass(frozen=True)
class DatasetPaths:
    dataset: str
    root: Path
    manifest_path: Path
    index_path: Path
    screenings_path: Path
    screened_index_path: Path
    ideation_keep_path: Path
    ideation_keep_ids_path: Path
    raw_jsonl_path: Path
    raw_path: Path
    record_embeddings_path: Path
    record_clusters_path: Path
    record_cluster_selection_path: Path
    insights_path: Path
    embeddings_path: Path
    clusters_path: Path
    mindmap_path: Path

    def ensure_root(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)


def build_dataset_paths(dataset_slug: str) -> DatasetPaths:
    dataset = normalize_dataset_slug(dataset_slug)
    root = DATA_ROOT / dataset
    return DatasetPaths(
        dataset=dataset,
        root=root,
        manifest_path=root / "manifest.json",
        index_path=root / "index.json",
        screenings_path=root / "screenings.jsonl",
        screened_index_path=root / "screened_index.json",
        ideation_keep_path=root / "screen_keep_ideation.json",
        ideation_keep_ids_path=root / "screen_keep_ideation_ids.txt",
        raw_jsonl_path=root / "raw_records.jsonl",
        raw_path=root / "raw_records.json",
        record_embeddings_path=root / "record_embeddings.npz",
        record_clusters_path=root / "record_clusters.json",
        record_cluster_selection_path=root / "record_cluster_representatives.json",
        insights_path=root / "insights.jsonl",
        embeddings_path=root / "embeddings.npz",
        clusters_path=root / "clustered_insights.json",
        mindmap_path=root / "mindmap.json",
    )
