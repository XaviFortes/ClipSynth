"""JSON-backed clip library storage shared across extract, validate, and render."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .music_utils import midi_to_note_name

LIBRARY_FILENAME = "library.json"


def library_path(workspace: Path) -> Path:
    return workspace / LIBRARY_FILENAME


def load_library(workspace: Path) -> dict[str, Any]:
    """Load workspace/library.json or return an empty library structure."""
    path = library_path(workspace)
    if not path.exists():
        return {"version": 1, "scanned_videos": [], "clips": []}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("version", 1)
    data.setdefault("scanned_videos", [])
    data.setdefault("clips", [])
    return data


def save_library(workspace: Path, data: dict[str, Any]) -> Path:
    """Atomically write workspace/library.json."""
    workspace.mkdir(parents=True, exist_ok=True)
    path = library_path(workspace)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(path)
    return path


def update_clip(
    workspace: Path,
    clip_id: str,
    *,
    status: str | None = None,
    midi_note: int | None = None,
    trim_start_offset: float | None = None,
) -> dict[str, Any]:
    """Update a single clip's validation status or note override and persist."""
    lib = load_library(workspace)
    for clip in lib["clips"]:
        if clip["id"] == clip_id:
            if status is not None:
                if status not in ("pending", "kept", "rejected"):
                    raise ValueError(f"Invalid status: {status}")
                clip["status"] = status
            if midi_note is not None:
                clip["midi_note"] = int(midi_note)
                clip["note_name"] = midi_to_note_name(int(midi_note))
            if trim_start_offset is not None:
                clip["trim_start_offset"] = float(trim_start_offset)
            save_library(workspace, lib)
            return clip
    raise KeyError(f"Clip not found: {clip_id}")


def get_kept_clips(workspace: Path) -> list[dict[str, Any]]:
    """Return all clips marked as 'kept'."""
    lib = load_library(workspace)
    return [c for c in lib["clips"] if c.get("status") == "kept"]
