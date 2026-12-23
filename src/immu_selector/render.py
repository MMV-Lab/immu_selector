"""Drawing plot data onto a matplotlib Figure (used by the dock and, later, export)."""

from __future__ import annotations

import hashlib

import numpy as np
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure

from immu_selector.plots import BarPlot, CellKey, GroupStyle, Plot, ScatterPlot


JITTER = 0.12  # largest sideways offset of a point in a bar plot
SLANTED_LABEL = 0.25  # inches each Group needs for a slanted name
PICK_MARGIN = 1.5  # pixels around a point that still count as a hit


class Drawing:
    """A drawn plot that knows which Cell each point belongs to."""

    def __init__(self, points: list[tuple[PathCollection, list[CellKey]]]):
        self._points = points
        self._rings: list[PathCollection] = []
        for collection, _cells in points:
            # Settle the limits now, so highlighting never rescales the axes.
            ax = collection.axes
            ax.get_xlim(), ax.get_ylim()
            ax.autoscale(False)

    def cells_at(self, event) -> list[CellKey]:
        """The Cells of every point under a matplotlib mouse event.

        Measured in screen pixels: matplotlib's own `contains` scales its
        tolerance with the marker and hits points far from the click. Points
        on the edge of the axes (value 0) count too, so `inaxes` is ignored."""
        hits: list[CellKey] = []
        for collection, cells in self._points:
            pixels = collection.axes.transData.transform(collection.get_offsets())
            radius = np.sqrt(collection.get_sizes()[0]) / 2 * self._dpi(collection) / 72
            distance = np.hypot(pixels[:, 0] - event.x, pixels[:, 1] - event.y)
            hits += [cells[i] for i in np.flatnonzero(distance <= radius + PICK_MARGIN)]
        return hits

    @staticmethod
    def _dpi(collection: PathCollection) -> float:
        return collection.get_figure(root=True).dpi

    def highlight(self, cell: CellKey | None) -> int:
        """Mark every point of `cell` (replacing the last highlight) and
        return how many there are."""
        for ring in self._rings:
            ring.remove()
        self._rings = []
        count = 0
        for collection, cells in self._points:
            indices = [i for i, key in enumerate(cells) if key == cell]
            if indices:
                x, y = np.asarray(collection.get_offsets())[indices].T
                self._rings.append(
                    collection.axes.scatter(
                        x, y, s=110, color="yellow", edgecolors="black", linewidths=1.5, zorder=10
                    )
                )
                count += len(indices)
        return count


def draw(figure: Figure, plot: Plot, style: GroupStyle) -> Drawing:
    figure.clear()
    figure.set_layout_engine("none")
    if isinstance(plot, ScatterPlot):
        points = _draw_scatter(figure, plot, style)
    else:
        points = _draw_bar(figure, plot, style)
    return Drawing(points)


def _draw_scatter(
    figure: Figure, plot: ScatterPlot, style: GroupStyle
) -> list[tuple[PathCollection, list[CellKey]]]:
    drawn = []
    # The legend goes below the axes: with many Groups it would hide points.
    figure.set_layout_engine("constrained")
    ax = figure.subplots()
    for series in plot.series:
        if not series.points:
            continue
        color = style.color(series.group)
        r = "" if series.pearson_r is None else f", r={series.pearson_r:.2f}"
        collection = ax.scatter(
            [p.x for p in series.points],
            [p.y for p in series.points],
            s=22,
            alpha=0.55,
            color=color,
            marker=style.shape(series.group),
            edgecolors="none",
            label=f"{series.group} (n={len(series.points)}{r})",
            zorder=2,
        )
        drawn.append((collection, [p.cell for p in series.points]))
        if series.fit is not None:
            ax.plot(*series.fit.curve(), color=color, linewidth=1.6, linestyle="--", zorder=3)
    if plot.log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel(plot.xlabel)
    ax.set_ylabel(plot.ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.5, zorder=0, which="both" if plot.log else "major")
    figure.suptitle(plot.title)
    if plot.points:
        figure.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    return drawn


def _jitter(cell: CellKey) -> float:
    """A sideways offset fixed by the Cell, so points stay where they are when
    other Cells are excluded, and a Cell has the same offset in every panel."""
    digest = hashlib.blake2b(f"{cell[0]}/{cell[1]}".encode(), digest_size=4).digest()
    return (int.from_bytes(digest, "big") / 0xFFFFFFFF * 2 - 1) * JITTER


def _draw_bar(
    figure: Figure, plot: BarPlot, style: GroupStyle
) -> list[tuple[PathCollection, list[CellKey]]]:
    drawn = []
    n = max(len(plot.categories), 1)
    # Side by side if the Group names fit, otherwise stacked: each panel then
    # has the full width, and the names appear once, below the last one.
    slot = (figure.get_figwidth() / n - 0.8) / max(len(plot.groups), 1)
    stacked = n > 1 and slot < SLANTED_LABEL
    if stacked:
        axes = figure.subplots(n, 1, sharex=True, squeeze=False)[:, 0]
        slot = (figure.get_figwidth() - 0.8) / max(len(plot.groups), 1)
    else:
        axes = figure.subplots(1, n, squeeze=False)[0]
    x = np.arange(len(plot.groups), dtype=np.float64)
    rotate = any(len(g) > 6 for g in plot.groups) or len(plot.groups) > 4
    for index, (category, ax) in enumerate(zip(plot.categories, axes)):
        means, stds = [], []
        for pos, group in zip(x, plot.groups):
            points = plot.select(index, group)
            values = np.asarray([p.value for p in points], dtype=np.float64)
            means.append(values.mean() if values.size else np.nan)
            stds.append(values.std() if values.size else np.nan)
            if values.size:
                jitter = np.array([_jitter(p.cell) for p in points])
                collection = ax.scatter(
                    pos + jitter,
                    values,
                    s=14,
                    marker=style.shape(group),
                    color=style.color(group),
                    edgecolors="black",
                    linewidths=0.3,
                    alpha=0.8,
                    zorder=3,
                )
                drawn.append((collection, [p.cell for p in points]))
        ax.bar(
            x,
            means,
            width=0.6,
            yerr=stds,
            capsize=3,
            color=[style.color(g) for g in plot.groups],
            alpha=0.45,
            edgecolor="black",
            linewidth=0.6,
            zorder=2,
        )
        ax.set_xticks(x)
        if slot < SLANTED_LABEL:
            ax.set_xticklabels(plot.groups, rotation=90, fontsize=8)
        elif rotate:
            ax.set_xticklabels(plot.groups, rotation=45, ha="right", rotation_mode="anchor")
        else:
            ax.set_xticklabels(plot.groups)
        ax.set_title(category, fontsize=10)
        if index == 0 or stacked:
            ax.set_ylabel(plot.ylabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.grid(True, linestyle=":", alpha=0.5, zorder=0)
    figure.suptitle(plot.title)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return drawn
