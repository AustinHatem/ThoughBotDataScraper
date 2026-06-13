from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .io_utils import read_json, write_json
from .paths import DatasetPaths
from .screening import build_screened_index, load_screenings


def _load_screened_rows(paths: DatasetPaths) -> list[dict[str, Any]]:
    rows = read_json(paths.screened_index_path)
    if isinstance(rows, list) and rows:
        return rows

    index = read_json(paths.index_path) or []
    screenings = load_screenings(paths)
    rows = build_screened_index(index, screenings)
    write_json(paths.screened_index_path, rows)
    return rows


def build_ideation_selection(
    paths: DatasetPaths,
    *,
    adjacent_fraction: float = 0.5,
) -> dict[str, Any]:
    if not paths.index_path.exists():
        raise SystemExit(f"Missing {paths.index_path}. Run an index step first.")
    if not paths.screenings_path.exists():
        raise SystemExit(f"Missing {paths.screenings_path}. Run the screen step first.")

    adjacent_fraction = max(0.0, min(float(adjacent_fraction), 1.0))
    rows = _load_screened_rows(paths)
    screened = [row for row in rows if row.get("screen_fit_score") is not None]
    if not screened:
        raise SystemExit("No screened records found.")

    strong = [row for row in screened if int(row.get("screen_fit_score", 0)) >= 4]
    adjacent = [row for row in screened if int(row.get("screen_fit_score", 0)) == 3]
    adjacent.sort(
        key=lambda row: (
            -int(row.get("screen_confidence", 0)),
            -int(row.get("score", 0)),
            str(row.get("id") or ""),
        )
    )

    adjacent_selected = math.ceil(len(adjacent) * adjacent_fraction)
    keep_adjacent = adjacent[:adjacent_selected]
    selected_ids = {str(row["id"]) for row in strong}
    selected_ids.update(str(row["id"]) for row in keep_adjacent)

    selected = [row for row in rows if str(row.get("id") or "") in selected_ids]
    selected.sort(
        key=lambda row: (
            -int(row.get("screen_fit_score", 0)),
            -int(row.get("screen_confidence", 0)),
            -int(row.get("score", 0)),
        )
    )

    return {
        "policy": {
            "description": (
                "All strong-fit records (fit_score 4-5) plus the top portion of adjacent "
                "records (fit_score 3) for ideation."
            ),
            "include_strong_fit_scores": [4, 5],
            "adjacent_fit_score": 3,
            "adjacent_fraction": adjacent_fraction,
            "adjacent_selected": adjacent_selected,
            "adjacent_total": len(adjacent),
            "sort": ["screen_confidence desc", "source score desc", "id asc"],
        },
        "counts": {
            "screened_total": len(screened),
            "strong_total": len(strong),
            "adjacent_total": len(adjacent),
            "selected_total": len(selected),
        },
        "selected": selected,
    }


def save_ideation_selection(
    paths: DatasetPaths,
    *,
    adjacent_fraction: float = 0.5,
) -> dict[str, Any]:
    payload = build_ideation_selection(paths, adjacent_fraction=adjacent_fraction)
    write_json(paths.ideation_keep_path, payload)
    ids = [str(row["id"]) for row in payload["selected"]]
    paths.ideation_keep_ids_path.write_text("\n".join(ids) + ("\n" if ids else ""), encoding="utf-8")
    return payload


def load_selection_ids(path: str | Path) -> set[str]:
    selection_path = Path(path).expanduser().resolve()
    if not selection_path.exists():
        raise SystemExit(f"Missing selection file {selection_path}")

    if selection_path.suffix.lower() == ".txt":
        return {
            line.strip()
            for line in selection_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    payload = read_json(selection_path)
    if isinstance(payload, dict):
        if isinstance(payload.get("selected"), list):
            return {
                str(item.get("id") or "").strip()
                for item in payload["selected"]
                if isinstance(item, dict) and str(item.get("id") or "").strip()
            }
        if isinstance(payload.get("ids"), list):
            return {str(item).strip() for item in payload["ids"] if str(item).strip()}
    if isinstance(payload, list):
        ids: set[str] = set()
        for item in payload:
            if isinstance(item, dict):
                identifier = str(item.get("id") or "").strip()
            else:
                identifier = str(item or "").strip()
            if identifier:
                ids.add(identifier)
        return ids

    raise SystemExit(
        f"Don't know how to read selection ids from {selection_path}. "
        "Use a .txt file, a JSON list, or a JSON object with `selected` or `ids`."
    )


def show_selection_status(paths: DatasetPaths) -> None:
    print(
        f"Ideation keep set: {'yes' if paths.ideation_keep_path.exists() else 'no'}  ({paths.ideation_keep_path})"
    )
    if paths.ideation_keep_path.exists():
        try:
            payload = read_json(paths.ideation_keep_path) or {}
        except json.JSONDecodeError:
            print("  Selection file is currently being written; try status again in a moment.")
            return
        counts = payload.get("counts") or {}
        policy = payload.get("policy") or {}
        print(f"  Selected records: {int(counts.get('selected_total', 0))}")
        print(f"  Strong-fit records: {int(counts.get('strong_total', 0))}")
        print(f"  Adjacent selected: {int(policy.get('adjacent_selected', 0))}")
