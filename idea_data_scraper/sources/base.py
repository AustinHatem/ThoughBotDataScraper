from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar


SOURCE_REGISTRY: dict[str, type["BaseSource"]] = {}


def register_source(cls: type["BaseSource"]) -> type["BaseSource"]:
    SOURCE_REGISTRY[cls.name] = cls
    return cls


@dataclass
class BaseSource(ABC):
    dataset: str

    name: ClassVar[str]

    @classmethod
    @abstractmethod
    def add_arguments(cls, parser) -> None:
        """Add CLI arguments for this source's index step."""

    @classmethod
    @abstractmethod
    def from_namespace(cls, args) -> "BaseSource":
        """Construct a source instance from argparse namespace data."""

    @classmethod
    @abstractmethod
    def from_config(cls, dataset: str, config: dict[str, Any]) -> "BaseSource":
        """Recreate a source instance from manifest config."""

    @abstractmethod
    def to_config(self) -> dict[str, Any]:
        """Persist only JSON-serializable source settings to the dataset manifest."""

    def default_dataset_description(self) -> str:
        return f"{self.name} source data for {self.dataset}"

    def default_item_label(self) -> str:
        return "record"

    def default_supporting_label(self) -> str:
        return "supporting text"

    def default_output_goal(self) -> str:
        return (
            "Extract atomic, tweet-sized ideas that can later be turned into standalone posts. "
            "Each insight should capture one specific idea rather than summarizing the whole source item."
        )

    def default_voice_context(self) -> str:
        return (
            "Favor specific, vivid phrasing. Preserve useful tension or edge from the source when it is "
            "actually there, but do not invent facts."
        )

    @abstractmethod
    def build_index(self) -> list[dict[str, Any]]:
        """Return lightweight records used to decide what should be fetched in full."""

    @abstractmethod
    def fetch_record(self, meta: dict[str, Any]) -> dict[str, Any]:
        """Return the full normalized record, including supporting_texts."""
