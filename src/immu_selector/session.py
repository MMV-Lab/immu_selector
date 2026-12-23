"""The headless core: everything the dock widget does goes through a Session.

A Session opens one Experiment directory, offers its selectable Markers and,
for the Current selection, loads every Image containing it into one stack,
computes per-cell metrics and builds the plot data.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from immu_selector.correlation import correlation_table
from immu_selector.experiment import (
    NUCLEAR_STAIN,
    Experiment,
    ImageEntry,
    LoadedImage,
    load_image,
    scan_experiment,
)
from immu_selector.export import write_export
from immu_selector.metrics import (
    cell_metrics,
    distance_metrics,
    pair_metrics,
    ratio_metric,
    swap_pair,
)
from immu_selector.plots import CellKey, GroupStyle, Plot, selection_plots
from immu_selector.progress import (
    Progress,
    ProgressError,
    load_progress,
    save_progress,
    session_file,
    set_aside,
)
from immu_selector.stacks import PackedPlane, PlaneStack, channel_stacks, packed_stack

__all__ = ["CellKey", "Session", "Selection"]

# Images loaded at once; half the cores, so that napari stays responsive.
LOADING_THREADS = max(1, min(8, (os.cpu_count() or 2) // 2))


@dataclass
class Selection:
    """What the Current selection loaded: Images in stack order and their
    stacked (image, y, x) layers, zero-padded to the largest Image.

    Only the measurements and compressed Segmentations are in memory;
    intensities are read from the Image files as they are shown."""

    markers: tuple[str, ...]
    image_ids: list[str]
    intensities: dict[str, PlaneStack]
    masks: dict[str, PlaneStack]
    cells: PlaneStack
    nuclear: PlaneStack | None
    nuclei: PlaneStack
    rows: list[dict]
    style: GroupStyle
    plots: list[Plot]
    warnings: list[str] = field(default_factory=list)

    def stack_index(self, image_id: str) -> int:
        return self.image_ids.index(image_id)

    def row(self, cell: CellKey) -> dict | None:
        """The Cell's metrics, or None if it isn't part of this selection."""
        for row in self.rows:
            if (row["image_id"], int(row["cell_id"])) == cell:
                return row
        return None

    def excluded_stack(self, is_excluded: Callable[[CellKey], bool]) -> PlaneStack:
        """1 inside excluded Cells and 0 elsewhere, always up to date."""

        def plane(index: int) -> np.ndarray:
            cells = self.cells[index]
            excluded = [i for i in np.unique(cells) if i and is_excluded((self.image_ids[index], int(i)))]
            return np.isin(cells, excluded).astype(np.uint8)

        return PlaneStack(self.cells.shape, np.uint8, plane)

    def cell_at(self, index: int, y: int, x: int) -> CellKey | None:
        """The Cell at a stack position, or None on background or outside."""
        shape = self.cells.shape
        if not (0 <= index < shape[0] and 0 <= y < shape[1] and 0 <= x < shape[2]):
            return None
        label = int(self.cells[index, y, x])
        return (self.image_ids[index], label) if label else None


class Session:
    def __init__(self, experiment: Experiment):
        self._experiment = experiment
        self.selection: Selection | None = None
        self.selected_cell: CellKey | None = None
        self.save_error: str | None = None
        self._unreadable_file = False
        # Exclusions belong to the Cell, not to the selection (ADR 0002), so
        # they may name Cells of Images that aren't loaded. In order of exclusion.
        try:
            self._progress = load_progress(experiment.directory)
        except ProgressError as exc:
            self._progress = Progress()
            self._unreadable_file = True
            experiment.warnings.insert(
                0, f"could not read {session_file(experiment.directory)}, starting clean: {exc}"
            )
        self._excluded = self._progress.excluded

    @classmethod
    def open(cls, directory: str | Path) -> "Session":
        return cls(scan_experiment(Path(directory)))

    @property
    def directory(self) -> Path:
        return self._experiment.directory

    @property
    def last_markers(self) -> tuple[str, ...]:
        """The selection to resume with: the last one, if it is still possible."""
        markers = self._progress.selection
        return markers if self._problem_with(markers) is None else ()

    def _save(self) -> None:
        """Write the session file. A failure must not stop the review, so it
        is kept in `save_error`, and the next change tries again."""
        try:
            if self._unreadable_file:
                set_aside(self.directory)
                self._unreadable_file = False
            save_progress(self.directory, self._progress)
            self.save_error = None
        except OSError as exc:
            self.save_error = f"Progress could not be saved: {exc}"

    @property
    def warnings(self) -> list[str]:
        return list(self._experiment.warnings)

    @property
    def image_count(self) -> int:
        return len(self._experiment.images)

    def selectable_markers(self) -> list[str]:
        return self._experiment.selectable_markers()

    def partners(self, marker: str) -> list[str]:
        """Markers that can form a Marker pair with `marker`."""
        return self._experiment.partners(marker)

    def _problem_with(self, markers: tuple[str, ...]) -> str | None:
        if len(markers) not in (1, 2) or len(set(markers)) != len(markers):
            return "select one Marker or two different Markers"
        unknown = [m for m in markers if m not in self.selectable_markers()]
        if unknown:
            return f"not a selectable Marker: {', '.join(unknown)}"
        if len(markers) == 2 and markers[1] not in self.partners(markers[0]):
            return f"no Image contains both {markers[0]} and {markers[1]}"
        return None

    def select(self, markers: str | tuple[str, ...] | list[str]) -> Selection:
        """Make one Marker or an ordered Marker pair the Current selection."""
        steps = self.load(markers)
        while True:
            try:
                next(steps)
            except StopIteration as finished:
                return self.adopt(finished.value)

    def load(
        self, markers: str | tuple[str, ...] | list[str]
    ) -> Generator[tuple[int, int], None, Selection]:
        """Load and measure a selection step by step, yielding (Images done,
        Images in total) and returning a Selection for `adopt`.

        It leaves the Session untouched, so it can run in another thread and
        be abandoned at any step."""
        markers = (markers,) if isinstance(markers, str) else tuple(markers)
        problem = self._problem_with(markers)
        if problem is not None:
            raise ValueError(problem)
        entries = [
            entry
            for entry in self._experiment.images
            if all(m in entry.marker_channels() for m in markers)
        ]
        loaded: list[_MeasuredImage] = []
        rows: list[dict] = []
        # Images that name the Markers but lack a mask for one: without this
        # they would be missing from the results unnoticed.
        warnings = [
            f"skipped {image.path.name}: no mask for {', '.join(missing)}"
            for image in self._experiment.images
            if set(markers) <= set(image.name.channels)
            and (missing := [m for m in markers if m not in image.marker_channels()])
        ]
        yield 0, len(entries)
        pool = ThreadPoolExecutor(LOADING_THREADS)
        try:
            futures = [pool.submit(_load_and_measure, entry, markers) for entry in entries]
            for done, (entry, future) in enumerate(zip(entries, futures), start=1):
                try:
                    image = future.result()
                except (OSError, ValueError) as exc:
                    warnings.append(f"skipped {entry.path.name}: {exc}")
                else:
                    loaded.append(image)
                    rows += image.rows
                    warnings += image.warnings
                yield done, len(entries)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        entries = [image.entry for image in loaded]
        shape = (
            len(loaded),
            max((image.cells.shape[0] for image in loaded), default=0),
            max((image.cells.shape[1] for image in loaded), default=0),
        )
        has_nuclear = any(NUCLEAR_STAIN in e.name.channels for e in entries)
        channels = channel_stacks(
            entries,
            [*markers, *([NUCLEAR_STAIN] if has_nuclear else [])],
            shape,
            np.result_type(*(image.dtype for image in loaded)) if loaded else np.uint16,
        )
        return Selection(
            markers=markers,
            image_ids=[entry.image_id for entry in entries],
            intensities={m: channels[m] for m in markers},
            masks={m: packed_stack([i.masks[m] for i in loaded], shape) for m in markers},
            cells=packed_stack([i.cells for i in loaded], shape),
            nuclear=channels.get(NUCLEAR_STAIN),
            nuclei=packed_stack([i.nuclei for i in loaded], shape),
            rows=rows,
            style=GroupStyle.for_groups(entry.name.group for entry in entries),
            plots=[],
            warnings=warnings,
        )

    def adopt(self, selection: Selection) -> Selection:
        """Make a loaded Selection the Current selection."""
        self.selection = selection
        self._replot()
        if self.selected_cell is not None and selection.row(self.selected_cell) is None:
            self.selected_cell = None
        self.selection.warnings.extend(self._changed_exclusions())
        self._progress.selection = selection.markers
        self._save()
        return self.selection

    def unload(self) -> None:
        """Drop the Current selection, freeing its memory."""
        self.selection = None
        self.selected_cell = None

    def _changed_exclusions(self) -> list[str]:
        """Exclusions whose Cell has moved or gone since: the Segmentation was
        redone, so the Cell ID may now mean another Cell."""
        rows = {(r["image_id"], int(r["cell_id"])): r for r in self.selection.rows}
        changed = []
        for cell, (x, y) in self._excluded.items():
            if cell[0] not in self.selection.image_ids:
                continue
            row = rows.get(cell)
            if row is None or max(abs(row["centroid_x_px"] - x), abs(row["centroid_y_px"] - y)) > 1:
                changed.append(f"{cell[0]} cell {cell[1]}")
        if not changed:
            return []
        return [
            "The cell segmentation changed since these Cells were excluded, "
            f"please check them: {', '.join(changed)}"
        ]

    def select_cell(self, cell: CellKey | None) -> None:
        """Make `cell` the selected Cell; it must be in the Current selection."""
        if cell is not None and (self.selection is None or self.selection.row(cell) is None):
            raise ValueError(f"no Cell {cell} in the Current selection")
        self.selected_cell = cell

    def swap(self) -> Selection:
        """Reverse the order of the selected Marker pair, without reloading."""
        if self.selection is None or len(self.selection.markers) != 2:
            raise ValueError("no Marker pair selected")
        old = self.selection
        markers = old.markers[::-1]
        rows = [swap_pair(row, old.markers) for row in old.rows]
        self.selection = replace(old, markers=markers, rows=rows)
        self._replot()
        self._progress.selection = markers
        self._save()
        return self.selection

    def excluded_cells(self) -> list[CellKey]:
        """Every excluded Cell of the Experiment, oldest exclusion first."""
        return list(self._excluded)

    def is_excluded(self, cell: CellKey) -> bool:
        return cell in self._excluded

    def exclude(self, cell: CellKey) -> None:
        """Leave a Cell of the Current selection out of plots and statistics,
        under this and every other selection."""
        row = None if self.selection is None else self.selection.row(cell)
        if row is None:
            raise ValueError(f"no Cell {cell} in the Current selection")
        self._excluded[cell] = (row["centroid_x_px"], row["centroid_y_px"])
        self._replot()
        self._save()

    def include(self, *cells: CellKey) -> None:
        """Undo exclusions, also of Cells outside the Current selection."""
        for cell in cells:
            self._excluded.pop(cell, None)
        self._replot()
        self._save()

    def _included(self, rows: list[dict]) -> list[dict]:
        return [r for r in rows if (r["image_id"], int(r["cell_id"])) not in self._excluded]

    def _replot(self) -> None:
        if self.selection is not None:
            old = self.selection
            self.selection = replace(
                old, plots=selection_plots(old.markers, self._included(old.rows), old.style.groups)
            )

    def cells(self) -> list[dict]:
        """Per-cell metrics of the Current selection, one dict per Cell;
        excluded Cells are included and flagged under `excluded`."""
        if self.selection is None:
            return []
        return [
            {**row, "excluded": (row["image_id"], int(row["cell_id"])) in self._excluded}
            for row in self.selection.rows
        ]

    def correlations(self) -> list[dict]:
        """Per-Group correlation statistics of the selected Marker pair's
        per-cell means, without excluded Cells; empty for a single Marker."""
        if self.selection is None or len(self.selection.markers) != 2:
            return []
        return correlation_table(
            self.selection.markers,
            self._included(self.selection.rows),
            self.selection.style.groups,
        )

    def plots(self) -> list[Plot]:
        return [] if self.selection is None else list(self.selection.plots)

    def export_folder(self, output_dir: str | Path) -> Path:
        """Where `export` writes: `<output_dir>/<Experiment>/<A>[_<B>]`, so
        Experiments and selections exported to one place never mix."""
        if self.selection is None:
            raise ValueError("nothing is loaded")
        name = self.directory.resolve().name
        return Path(output_dir) / name / "_".join(self.selection.markers)

    def export(self, output_dir: str | Path) -> Path:
        """Write the Current selection's results and return their folder.
        Files of an earlier export there are overwritten."""
        folder = self.export_folder(output_dir)
        write_export(
            folder,
            markers=self.selection.markers,
            image_ids=self.selection.image_ids,
            cells=self.cells(),
            plots=self.plots(),
            style=self.selection.style,
            correlations=self.correlations(),
        )
        return folder


@dataclass
class _MeasuredImage:
    """What is kept of an Image once its Cells are measured."""

    entry: ImageEntry
    dtype: np.dtype
    masks: dict[str, PackedPlane]
    cells: PackedPlane
    nuclei: PackedPlane
    rows: list[dict]
    warnings: list[str]


def _load_and_measure(entry: ImageEntry, markers: tuple[str, ...]) -> _MeasuredImage:
    """Read one Image, measure its Cells and let go of its intensities."""
    image = load_image(entry, markers)
    distances = distance_metrics(
        image.cells, _nuclei_or_blank(image), image.masks, image.pixel_size_um
    )
    pairs = (
        pair_metrics(image.cells, image.intensities, image.masks, markers)
        if len(markers) == 2
        else {}
    )
    rows = []
    for row in cell_metrics(image.cells, image.intensities, image.masks):
        cell_id = int(row["cell_id"])
        if pairs:
            row.update(pairs[cell_id])
            row.update(ratio_metric(row, markers))
        rows.append(
            {
                "image_id": entry.image_id,
                "group": entry.name.group,
                "replicate": entry.name.replicate,
                **row,
                **distances[cell_id],
            }
        )
    return _MeasuredImage(
        entry=entry,
        dtype=image.intensities[markers[0]].dtype,
        masks={m: PackedPlane(mask.astype(np.uint8)) for m, mask in image.masks.items()},
        cells=PackedPlane(image.cells),
        nuclei=PackedPlane(_nuclei_or_blank(image)),
        rows=rows,
        warnings=image.warnings,
    )


def _nuclei_or_blank(image: LoadedImage) -> np.ndarray:
    return np.zeros_like(image.cells) if image.nuclei is None else image.nuclei
