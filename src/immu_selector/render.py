"""Drawing plot data onto a matplotlib Figure (used by the dock and, later, export)."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from immu_selector.plots import BarPlot, GroupStyle, Plot


def draw(figure: Figure, plot: Plot, style: GroupStyle) -> None:
    figure.clear()
    if isinstance(plot, BarPlot):
        _draw_bar(figure, plot, style)
    else:  # pragma: no cover - only bar plots exist so far
        raise TypeError(f"cannot draw {type(plot).__name__}")


def _draw_bar(figure: Figure, plot: BarPlot, style: GroupStyle) -> None:
    n = max(len(plot.categories), 1)
    axes = figure.subplots(1, n, squeeze=False)[0]
    x = np.arange(len(plot.groups), dtype=np.float64)
    rotate = any(len(g) > 6 for g in plot.groups) or len(plot.groups) > 4
    for index, (category, ax) in enumerate(zip(plot.categories, axes)):
        rng = np.random.default_rng(0)
        means, stds = [], []
        for pos, group in zip(x, plot.groups):
            values = np.asarray(plot.values(index, group), dtype=np.float64)
            means.append(values.mean() if values.size else np.nan)
            stds.append(values.std() if values.size else np.nan)
            if values.size:
                jitter = rng.uniform(-0.12, 0.12, size=values.size)
                ax.scatter(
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
        ax.set_xticklabels(plot.groups, rotation=45 if rotate else 0, ha="right" if rotate else "center")
        ax.set_title(category, fontsize=10)
        if index == 0:
            ax.set_ylabel(plot.ylabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.grid(True, linestyle=":", alpha=0.5, zorder=0)
    figure.suptitle(plot.title)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
