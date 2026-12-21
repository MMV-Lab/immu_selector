"""Per-cell metrics, following reference/09_metrics.py.

"Filtered" intensity is raw x Marker mask, so statistics over the
mask-positive pixels of a Cell are taken straight from the raw channel.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

Row = dict[str, float | None]


def intensity_columns(marker: str) -> list[str]:
    return [
        f"mean_{marker}",
        f"median_{marker}",
        f"std_{marker}",
        f"area_px_{marker}",
        f"raw_int_den_{marker}",
    ]


def cell_metrics(
    cells: np.ndarray,
    intensities: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
) -> list[Row]:
    """One row per Cell label (ascending), with geometry and, per Marker,
    mean/median/std over Marker-positive pixels in the Cell (0 when there are
    none), the positive area, and RawIntDen (sum of raw intensity over the
    whole Cell)."""
    rows: list[Row] = []
    slices = ndimage.find_objects(cells)
    for index, region in enumerate(slices):
        if region is None:
            continue
        cell_id = index + 1
        cell = cells[region] == cell_id
        ys, xs = np.nonzero(cell)
        row: Row = {
            "cell_id": float(cell_id),
            "centroid_x_px": float(xs.mean() + region[1].start),
            "centroid_y_px": float(ys.mean() + region[0].start),
            "cell_area_px": float(cell.sum()),
        }
        for marker, raw in intensities.items():
            raw_cell = raw[region]
            values = raw_cell[cell & masks[marker][region]].astype(np.float64)
            if values.size:
                mean, median, std = float(values.mean()), float(np.median(values)), float(values.std())
            else:
                mean = median = std = 0.0
            row[f"mean_{marker}"] = mean
            row[f"median_{marker}"] = median
            row[f"std_{marker}"] = std
            row[f"area_px_{marker}"] = float(values.size)
            row[f"raw_int_den_{marker}"] = float(np.sum(raw_cell[cell], dtype=np.float64))
        rows.append(row)
    return rows
