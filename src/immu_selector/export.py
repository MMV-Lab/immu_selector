"""Writing the results of a review: per-cell CSVs, plots and the correlation
table, formatted like the reference scripts' output."""

from __future__ import annotations

import csv
from pathlib import Path

from matplotlib.figure import Figure

from immu_selector.correlation import CORRELATION_COLUMNS
from immu_selector.metrics import intensity_columns
from immu_selector.plots import BarPlot, GroupStyle, Plot
from immu_selector.render import draw

DPI = 150
DECIMALS = 3
_INTEGER_COLUMNS = ("cell_id", "nucleus_id", "cell_area_px")


def cell_columns(markers: tuple[str, ...]) -> list[str]:
    columns = ["cell_id", "nucleus_id", "centroid_x_px", "centroid_y_px", "cell_area_px"]
    for marker in markers:
        columns += intensity_columns(marker)
    if len(markers) == 2:
        a, b = markers
        columns += [f"IoU_{a}_{b}", f"Pearson_{a}_{b}", f"Spearman_{a}_{b}"]
    columns += [f"median_distance_{marker}" for marker in markers]
    if len(markers) == 2:
        columns.append(f"ratio_{a}_{b}")
    return [*columns, "excluded"]


def write_export(
    folder: Path,
    *,
    markers: tuple[str, ...],
    image_ids: list[str],
    cells: list[dict],
    plots: list[Plot],
    style: GroupStyle,
    correlations: list[dict],
) -> None:
    """`cells/<Image ID>.csv`, `plots/<plot>.png` and, for a Marker pair,
    `cell_correlation.csv` below `folder`."""
    (folder / "cells").mkdir(parents=True, exist_ok=True)
    (folder / "plots").mkdir(exist_ok=True)
    columns = cell_columns(markers)
    for image_id in image_ids:
        rows = [
            {column: _cell_text(column, row[column]) for column in columns}
            for row in cells
            if row["image_id"] == image_id
        ]
        _write_csv(folder / "cells" / f"{image_id}.csv", columns, rows)
    if correlations:
        rows = [{c: _statistic_text(row[c]) for c in CORRELATION_COLUMNS} for row in correlations]
        _write_csv(folder / "cell_correlation.csv", CORRELATION_COLUMNS, rows)
    for plot in plots:
        figure = Figure(figsize=_figure_size(plot))
        draw(figure, plot, style)
        figure.savefig(folder / "plots" / f"{plot.key}.png", dpi=DPI)


def _figure_size(plot: Plot) -> tuple[float, float]:
    if isinstance(plot, BarPlot):
        panel = max(2.6, 0.55 * len(plot.groups) + 1.2)
        return max(panel * len(plot.categories), 0.11 * len(plot.title) + 1), 5.0
    return 7.5, 7.0


def _cell_text(column: str, value) -> str:
    if value is None:
        return ""
    if column == "excluded":
        return "true" if value else "false"
    if column in _INTEGER_COLUMNS or column.startswith("area_px_"):
        return str(int(value))
    return f"{round(value, DECIMALS):.{DECIMALS}f}"


def _statistic_text(value) -> str:
    if value is None:
        return ""
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
