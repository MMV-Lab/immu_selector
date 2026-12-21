"""Plot data: plain descriptions of each plot, every point keyed by its Cell.

Drawing lives in render.py; this module has no matplotlib dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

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

    def values(self, category: int, group: str) -> list[float]:
        return [p.value for p in self.points if p.category == category and p.group == group]


Plot = BarPlot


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
