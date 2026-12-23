"""Plot data: plain descriptions of each plot, every point keyed by its Cell.

Drawing lives in render.py; this module has no matplotlib dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from immu_selector.correlation import FitLine, correlate, fit_line, usable_cells

# Same palette and shapes as reference/10_plot.py; cycled by each Group's
# sorted index, so color and shape both mark the Group.
PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860",
    "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD", "#1B9E77", "#D95F02",
]
MARKER_SHAPES = ["o", "^", "s", "D", "v", "P", "X", "*", "h", "<", ">", "p"]

CellKey = tuple[str, int]  # (Image ID, cell label ID)


@dataclass(frozen=True)
class GroupStyle:
    groups: tuple[str, ...]

    @classmethod
    def for_groups(cls, groups) -> "GroupStyle":
        return cls(tuple(sorted(set(groups), key=str.lower)))

    def color(self, group: str) -> str:
        return PALETTE[self.groups.index(group) % len(PALETTE)]

    def shape(self, group: str) -> str:
        return MARKER_SHAPES[self.groups.index(group) % len(MARKER_SHAPES)]


@dataclass(frozen=True)
class BarPoint:
    category: int
    group: str
    value: float
    cell: CellKey


@dataclass(frozen=True)
class BarPlot:
    """One panel per category, one bar per Group (mean, error bar std over
    the Group's Cells), every Cell drawn as a point."""

    key: str
    title: str
    ylabel: str
    categories: tuple[str, ...]
    groups: tuple[str, ...]
    points: tuple[BarPoint, ...]

    def select(self, category: int, group: str) -> list[BarPoint]:
        return [p for p in self.points if p.category == category and p.group == group]


@dataclass(frozen=True)
class ScatterPoint:
    x: float
    y: float
    group: str
    cell: CellKey


@dataclass(frozen=True)
class ScatterSeries:
    """One Group's Cells, their fit line and Pearson r (None if undefined)."""

    group: str
    points: tuple[ScatterPoint, ...]
    fit: FitLine | None
    pearson_r: float | None


@dataclass(frozen=True)
class ScatterPlot:
    """Per-cell mean of one Marker against the other, one series per Group."""

    key: str
    title: str
    xlabel: str
    ylabel: str
    log: bool
    series: tuple[ScatterSeries, ...]

    @property
    def points(self) -> tuple[ScatterPoint, ...]:
        return tuple(point for series in self.series for point in series.points)


Plot = BarPlot | ScatterPlot


def bar_plot(
    *,
    key: str,
    title: str,
    ylabel: str,
    categories: list[tuple[str, str]],
    rows: list[dict],
    groups: tuple[str, ...],
) -> BarPlot:
    """categories: (label, column) pairs. Cells with a blank value in a
    column are left out of that category."""
    points = []
    for index, (_label, column) in enumerate(categories):
        for row in rows:
            value = row.get(column)
            if value is None:
                continue
            points.append(
                BarPoint(
                    category=index,
                    group=row["group"],
                    value=float(value),
                    cell=(row["image_id"], int(row["cell_id"])),
                )
            )
    return BarPlot(
        key=key,
        title=title,
        ylabel=ylabel,
        categories=tuple(label for label, _ in categories),
        groups=groups,
        points=tuple(points),
    )


def intensity_plot(marker: str, rows: list[dict], groups: tuple[str, ...]) -> BarPlot:
    return bar_plot(
        key=f"intensity_{marker}",
        title=f"{marker} intensity by group (per cell)",
        ylabel="Intensity (a.u.)",
        categories=[
            ("Mean", f"mean_{marker}"),
            ("Median", f"median_{marker}"),
            ("Std", f"std_{marker}"),
        ],
        rows=rows,
        groups=groups,
    )


def distance_plot(marker: str, rows: list[dict], groups: tuple[str, ...]) -> BarPlot:
    return bar_plot(
        key=f"distance_{marker}_nucleus",
        title=f"{marker}–nucleus distance by group (per cell)",
        ylabel="Distance (µm)",
        categories=[("Distance", f"median_distance_{marker}")],
        rows=rows,
        groups=groups,
    )


def colocalization_plot(pair: tuple[str, str], rows: list[dict], groups: tuple[str, ...]) -> BarPlot:
    a, b = pair
    return bar_plot(
        key=f"colocalization_{a}_{b}",
        title=f"{a}–{b} colocalization by group (per cell)",
        ylabel="Coefficient",
        categories=[(name, f"{name}_{a}_{b}") for name in ("IoU", "Pearson", "Spearman")],
        rows=rows,
        groups=groups,
    )


def ratio_plot(pair: tuple[str, str], rows: list[dict], groups: tuple[str, ...]) -> BarPlot:
    a, b = pair
    return bar_plot(
        key=f"ratio_{a}_{b}",
        title=f"{a}/{b} ratio by group (per cell)",
        ylabel="Ratio",
        categories=[(f"{a}/{b}", f"ratio_{a}_{b}")],
        rows=rows,
        groups=groups,
    )


def scatter_plot(
    pair: tuple[str, str], rows: list[dict], groups: tuple[str, ...], *, log: bool
) -> ScatterPlot:
    """Pearson r is that of the untransformed means in both versions, so it
    always agrees with the correlation table."""
    a, b = pair
    series = []
    for group in groups:
        points = tuple(
            ScatterPoint(
                x=float(row[f"mean_{a}"]),
                y=float(row[f"mean_{b}"]),
                group=group,
                cell=(row["image_id"], int(row["cell_id"])),
            )
            for row in usable_cells(rows, pair, group)
        )
        x, y = np.array([p.x for p in points]), np.array([p.y for p in points])
        series.append(
            ScatterSeries(group, points, fit_line(x, y, log=log), correlate(x, y)["pearson_r"])
        )
    return ScatterPlot(
        key=f"scatter_mean_{a}_{b}" + ("_log" if log else ""),
        title=f"Per-cell mean {a} vs {b} intensity" + (" (log–log)" if log else ""),
        xlabel=f"Mean {a} intensity (a.u.)",
        ylabel=f"Mean {b} intensity (a.u.)",
        log=log,
        series=tuple(series),
    )


def selection_plots(markers: tuple[str, ...], rows: list[dict], groups: tuple[str, ...]) -> list[Plot]:
    """Every plot of a Current selection, in display order."""
    plots: list[Plot] = [intensity_plot(m, rows, groups) for m in markers]
    plots += [distance_plot(m, rows, groups) for m in markers]
    if len(markers) == 2:
        plots += [
            colocalization_plot(markers, rows, groups),
            ratio_plot(markers, rows, groups),
            scatter_plot(markers, rows, groups, log=False),
            scatter_plot(markers, rows, groups, log=True),
        ]
    return plots
