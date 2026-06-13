from __future__ import annotations

from pathlib import Path

from .paths import PROJECT_ROOT, normalize_dataset_slug


SOURCE_TEMPLATE = """from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

from .base import BaseSource, register_source


@register_source
@dataclass
class {class_name}(BaseSource):
    name: ClassVar[str] = "{source_name}"

    seed_url: str

    @classmethod
    def add_arguments(cls, parser) -> None:
        parser.add_argument("--dataset", required=True, help="Dataset slug for output files.")
        parser.add_argument("--seed-url", required=True, help="Starting point for this scraper.")

    @classmethod
    def from_namespace(cls, args) -> "{class_name}":
        return cls(dataset=args.dataset, seed_url=args.seed_url)

    @classmethod
    def from_config(cls, dataset: str, config: dict[str, Any]) -> "{class_name}":
        return cls(dataset=dataset, **config)

    def to_config(self) -> dict[str, Any]:
        return {{"seed_url": self.seed_url}}

    def default_dataset_description(self) -> str:
        return "Describe this dataset clearly so the distillation prompt has context."

    def default_item_label(self) -> str:
        return "record"

    def default_supporting_label(self) -> str:
        return "supporting text"

    def build_index(self) -> list[dict[str, Any]]:
        # Return lightweight records here.
        return []

    def fetch_record(self, meta: dict[str, Any]) -> dict[str, Any]:
        # Return the full normalized record here, including supporting_texts.
        raise NotImplementedError("Implement fetch_record() for this source.")
"""


def _class_name_from_source(source_name: str) -> str:
    parts = source_name.replace(".", "_").split("_")
    return "".join(part.capitalize() for part in parts if part) + "Source"


def scaffold_source(source_name: str) -> Path:
    normalized = normalize_dataset_slug(source_name).replace("-", "_")
    destination = PROJECT_ROOT / "idea_data_scraper" / "sources" / f"{normalized}.py"
    if destination.exists():
        raise FileExistsError(f"{destination} already exists")

    destination.write_text(
        SOURCE_TEMPLATE.format(
            class_name=_class_name_from_source(normalized),
            source_name=normalized,
        ),
        encoding="utf-8",
    )
    return destination
