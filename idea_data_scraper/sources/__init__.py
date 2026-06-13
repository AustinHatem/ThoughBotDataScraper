from __future__ import annotations

import importlib
import pkgutil

from .base import SOURCE_REGISTRY


def load_sources() -> dict[str, type]:
    for module_info in pkgutil.iter_modules(__path__):
        if module_info.name.startswith("_") or module_info.name == "base":
            continue
        importlib.import_module(f"{__name__}.{module_info.name}")
    return SOURCE_REGISTRY
