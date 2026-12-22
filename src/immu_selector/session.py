"""The headless core: everything the dock widget does goes through a Session.

A Session opens one Experiment directory, offers its selectable Markers and,
for the Current selection, loads every Image containing it into one stack,
computes per-cell metrics and builds the plot data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from immu_selector.experiment import Experiment, LoadedImage, load_image, scan_experiment
from immu_selector.metrics import cell_metrics
from immu_selector.plots import CellKey, GroupStyle, Plot, intensity_plot

__all__ = ["CellKey", "Session", "Selection"]


@dataclass
class Selection:
    """What the Current selection loaded: Images in stack order and their
    stacked (image, y, x) layers, zero-padded to the largest Image."""

    markers: tuple[str, ...]
    image_ids: list[str]
    intensities: dict[str, np.ndarray]
    masks: dict[str, np.ndarray]
    cells: np.ndarray
    nuclear: np.ndarray | None
    rows: list[dict]
    style: GroupStyle
    plots: list[Plot]
    warnings: list[str] = field(default_factory=list)

    def stack_index(self, image_id: str) -> int:
        return self.image_ids.index(image_id)


class Session:
    def __init__(self, experiment: Experiment):
        self._experiment = experiment
        self.selection: Selection | None = None

    @classmethod
    def open(cls, directory: str | Path) -> "Session":
        return cls(scan_experiment(Path(directory)))

    @property
    def directory(self) -> Path:
        return self._experiment.directory

    @property
    def warnings(self) -> list[str]:
        return list(self._experiment.warnings)

    @property
    def image_count(self) -> int:
        return len(self._experiment.images)

    def selectable_markers(self) -> list[str]:
        return self._experiment.selectable_markers()

    def select(self, markers: str | tuple[str, ...] | list[str]) -> Selection:
        """Make `markers` (one Marker for now) the Current selection."""
        if isinstance(markers, str):
            markers = (markers,)
        markers = tuple(markers)
        if len(markers) != 1:
            raise ValueError("select one Marker")
        unknown = [m for m in markers if m not in self.selectable_markers()]
        if unknown:
            raise ValueError(f"not a selectable Marker: {', '.join(unknown)}")

        loaded: list[LoadedImage] = []
        warnings: list[str] = []
        for entry in self._experiment.images:
            if not all(m in entry.marker_channels() for m in markers):
                continue
            try:
                loaded.append(load_image(entry, markers))
            except (OSError, ValueError) as exc:
                warnings.append(f"skipped {entry.path.name}: {exc}")

        rows: list[dict] = []
        for image in loaded:
            for row in cell_metrics(image.cells, image.intensities, image.masks):
                rows.append(
                    {
                        "image_id": image.entry.image_id,
                        "group": image.entry.name.group,
                        "replicate": image.entry.name.replicate,
                        **row,
                    }
                )
        style = GroupStyle.for_groups(image.entry.name.group for image in loaded)
        plots: list[Plot] = [intensity_plot(m, rows, style.groups) for m in markers]

        self.selection = Selection(
            markers=markers,
            image_ids=[image.entry.image_id for image in loaded],
            intensities={m: _stack([i.intensities[m] for i in loaded]) for m in markers},
            masks={m: _stack([i.masks[m] for i in loaded]) for m in markers},
            cells=_stack([i.cells for i in loaded]),
            nuclear=(
                _stack([i.nuclear for i in loaded])
                if loaded and all(i.nuclear is not None for i in loaded)
                else None
            ),
            rows=rows,
            style=style,
            plots=plots,
            warnings=warnings,
        )
        return self.selection

    def cells(self) -> list[dict]:
        """Per-cell metrics of the Current selection, one dict per Cell."""
        return [] if self.selection is None else list(self.selection.rows)

    def plots(self) -> list[Plot]:
        return [] if self.selection is None else list(self.selection.plots)


def _stack(planes: list[np.ndarray]) -> np.ndarray:
    """Stack 2D arrays along a new first axis, zero-padding to the largest."""
    if not planes:
        return np.zeros((0, 0, 0))
    height = max(p.shape[0] for p in planes)
    width = max(p.shape[1] for p in planes)
    dtype = np.result_type(*planes)
    out = np.zeros((len(planes), height, width), dtype=dtype)
    for index, plane in enumerate(planes):
        out[index, : plane.shape[0], : plane.shape[1]] = plane
    return out
