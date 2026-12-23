"""The session file: review progress saved inside the Experiment directory."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from immu_selector.plots import CellKey

FOLDER = ".immu_selector"
VERSION = 1


@dataclass
class Progress:
    """What survives closing napari. `excluded` maps each excluded Cell to its
    centroid (x, y), by which a changed Segmentation can be noticed."""

    selection: tuple[str, ...] = ()
    excluded: dict[CellKey, tuple[float, float]] = field(default_factory=dict)


class ProgressError(ValueError):
    """A session file that exists but can't be understood."""


def session_file(directory: Path) -> Path:
    return directory / FOLDER / "session.json"


def load_progress(directory: Path) -> Progress:
    path = session_file(directory)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return Progress()
    except (OSError, UnicodeDecodeError) as exc:
        raise ProgressError(str(exc)) from exc
    try:
        data = json.loads(text)
        if data["version"] != VERSION:
            raise ProgressError(f"unknown version {data['version']!r}")
        return Progress(
            selection=tuple(str(marker) for marker in data["selection"]),
            excluded={
                (str(e["image_id"]), int(e["cell_id"])): (float(e["x"]), float(e["y"]))
                for e in data["excluded"]
            },
        )
    except ProgressError:
        raise
    except (ValueError, KeyError, TypeError) as exc:
        raise ProgressError(f"{type(exc).__name__}: {exc}") from exc


def save_progress(directory: Path, progress: Progress) -> None:
    """Replace the session file in one step, so a crash never leaves half of one."""
    path = session_file(directory)
    data = {
        "version": VERSION,
        "selection": list(progress.selection),
        "excluded": [
            {"image_id": image_id, "cell_id": cell_id, "x": round(x, 1), "y": round(y, 1)}
            for (image_id, cell_id), (x, y) in progress.excluded.items()
        ],
    }
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def set_aside(directory: Path) -> Path:
    """Move an unreadable session file out of the way without losing it."""
    path = session_file(directory)
    number = 1
    while (kept := path.with_name(f"session.unreadable-{number}.json")).exists():
        number += 1
    os.replace(path, kept)
    return kept
