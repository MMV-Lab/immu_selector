"""Per-Group relation of a Marker pair's per-cell means, following
reference/10_plot.py: the correlation table and the scatter fit lines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

CORRELATION_COLUMNS = [
    "marker_x", "marker_y", "group", "n_cells_total", "n_cells_used",
    "pearson_r", "pearson_p", "spearman_rho", "spearman_p",
]


@dataclass(frozen=True)
class FitLine:
    """Least-squares line over the Group's x range; for log-log plots it is
    fitted to log10 values: log10(y) = intercept + slope * log10(x)."""

    slope: float
    intercept: float
    x_min: float
    x_max: float
    log: bool

    def curve(self, n: int = 50) -> tuple[np.ndarray, np.ndarray]:
        if self.log:
            x = np.geomspace(self.x_min, self.x_max, n)
            return x, 10 ** (self.intercept + self.slope * np.log10(x))
        x = np.linspace(self.x_min, self.x_max, n)
        return x, self.intercept + self.slope * x


def usable_cells(rows: list[dict], pair: tuple[str, str], group: str) -> list[dict]:
    """The Group's Cells with a positive mean for both Markers. A mean of 0
    means no Marker-positive pixels and would distort fits and correlations."""
    a, b = pair
    return [
        row
        for row in rows
        if row["group"] == group and row[f"mean_{a}"] > 0 and row[f"mean_{b}"] > 0
    ]


def correlate(x: np.ndarray, y: np.ndarray) -> dict[str, float | None]:
    """Pearson and Spearman with p-values; None for fewer than 3 Cells or
    constant values."""
    if x.size < 3 or x.min() == x.max() or y.min() == y.max():
        return dict.fromkeys(("pearson_r", "pearson_p", "spearman_rho", "spearman_p"))
    pearson, spearman = stats.pearsonr(x, y), stats.spearmanr(x, y)
    return {
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
    }


def fit_line(x: np.ndarray, y: np.ndarray, *, log: bool) -> FitLine | None:
    if x.size < 3 or x.min() == x.max():
        return None
    slope, intercept = np.polyfit(np.log10(x), np.log10(y), 1) if log else np.polyfit(x, y, 1)
    return FitLine(float(slope), float(intercept), float(x.min()), float(x.max()), log)


def correlation_table(
    pair: tuple[str, str], rows: list[dict], groups: tuple[str, ...]
) -> list[dict]:
    """One row per Group with the CORRELATION_COLUMNS."""
    a, b = pair
    table = []
    for group in groups:
        used = usable_cells(rows, pair, group)
        x = np.array([row[f"mean_{a}"] for row in used])
        y = np.array([row[f"mean_{b}"] for row in used])
        table.append(
            {
                "marker_x": a,
                "marker_y": b,
                "group": group,
                "n_cells_total": sum(row["group"] == group for row in rows),
                "n_cells_used": len(used),
                **correlate(x, y),
            }
        )
    return table
