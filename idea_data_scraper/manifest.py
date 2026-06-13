from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from .io_utils import read_json, write_json
from .paths import DatasetPaths


DEFAULT_OUTPUT_GOAL = (
    "Extract atomic, tweet-sized ideas that can later be turned into standalone posts. "
    "Each insight should capture one specific idea rather than summarizing the whole source item."
)

DEFAULT_VOICE_CONTEXT = (
    "Favor specific, vivid phrasing. Preserve useful tension or edge from the source when it is "
    "actually there, but do not invent facts."
)


def utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


@dataclass
class DatasetManifest:
    dataset: str
    source_name: str
    source_config: dict[str, Any]
    dataset_description: str
    screen_niche: str | None = None
    item_label: str = "record"
    supporting_label: str = "supporting text"
    output_goal: str = DEFAULT_OUTPUT_GOAL
    voice_context: str = DEFAULT_VOICE_CONTEXT
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DatasetManifest":
        return cls(
            dataset=payload["dataset"],
            source_name=payload["source_name"],
            source_config=payload.get("source_config", {}),
            dataset_description=payload.get("dataset_description", payload["dataset"]),
            screen_niche=payload.get("screen_niche"),
            item_label=payload.get("item_label", "record"),
            supporting_label=payload.get("supporting_label", "supporting text"),
            output_goal=payload.get("output_goal", DEFAULT_OUTPUT_GOAL),
            voice_context=payload.get("voice_context", DEFAULT_VOICE_CONTEXT),
            created_at=payload.get("created_at", utc_now_iso()),
            updated_at=payload.get("updated_at", utc_now_iso()),
        )


def load_manifest(paths: DatasetPaths) -> DatasetManifest:
    payload = read_json(paths.manifest_path)
    if payload is None:
        raise FileNotFoundError(
            f"Missing manifest at {paths.manifest_path}. Run an index step for this dataset first."
        )
    return DatasetManifest.from_dict(payload)


def save_manifest(paths: DatasetPaths, manifest: DatasetManifest) -> None:
    manifest.updated_at = utc_now_iso()
    write_json(paths.manifest_path, manifest.to_dict())
