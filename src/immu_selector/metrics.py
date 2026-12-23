"""Per-cell metrics, following reference/09_metrics.py.

"Filtered" intensity is raw x Marker mask, so statistics over the
mask-positive pixels of a Cell are taken straight from the raw channel.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, stats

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


def included_nuclei(cells: np.ndarray, nuclei: np.ndarray) -> dict[int, int]:
    """Cell ID -> Nucleus ID, for Cells fully containing exactly one Nucleus."""
    inside = nuclei > 0
    if not inside.any():
        return {}
    # Distinct (Nucleus, Cell) pairs, counted through one combined index.
    width = int(cells.max()) + 1
    combined = np.bincount(nuclei[inside].astype(np.int64) * width + cells[inside])
    pairs = np.stack(np.divmod(np.flatnonzero(combined), width))
    nucleus_ids, touching = np.unique(pairs[0], return_counts=True)
    whole = set(nucleus_ids[touching == 1].tolist())  # lies in a single Cell (or background)
    found: dict[int, list[int]] = {}
    for nucleus_id, cell_id in pairs.T.tolist():
        if cell_id != 0 and nucleus_id in whole:
            found.setdefault(cell_id, []).append(nucleus_id)
    return {cell_id: ids[0] for cell_id, ids in found.items() if len(ids) == 1}


def distance_metrics(
    cells: np.ndarray,
    nuclei: np.ndarray,
    masks: dict[str, np.ndarray],
    pixel_size_um: float | None,
) -> dict[int, Row]:
    """Per Cell ID: `nucleus_id` and, per Marker, `median_distance_<Marker>`:
    the area-weighted mean distance (um) from the centroids of the Marker's
    connected components in the Cell to the nearest Nucleus pixel. The column
    keeps the reference script's name although the value is a mean.

    Both are None unless the Cell fully contains exactly one Nucleus. The
    distance is also None without Marker-positive pixels or a pixel size.
    The Nucleus lies inside the Cell, so working on the Cell's bounding box
    gives the same distances as the whole Image."""
    nucleus_of = included_nuclei(cells, nuclei)
    result: dict[int, Row] = {}
    for index, region in enumerate(ndimage.find_objects(cells)):
        if region is None:
            continue
        cell_id = index + 1
        nucleus_id = nucleus_of.get(cell_id)
        row: Row = {"nucleus_id": None if nucleus_id is None else float(nucleus_id)}
        row.update({f"median_distance_{marker}": None for marker in masks})
        result[cell_id] = row
        if nucleus_id is None or pixel_size_um is None:
            continue
        cell = cells[region] == cell_id
        to_nucleus = ndimage.distance_transform_edt(
            nuclei[region] != nucleus_id, sampling=pixel_size_um
        )
        for marker, mask in masks.items():
            row[f"median_distance_{marker}"] = _component_distance(
                cell & mask[region], to_nucleus, (region[0].start, region[1].start)
            )
    return result


def _component_distance(
    objects: np.ndarray, to_nucleus: np.ndarray, origin: tuple[int, int]
) -> float | None:
    labels, count = ndimage.label(objects, structure=np.ones((3, 3), dtype=int))
    if count == 0:
        return None
    ids = np.arange(1, count + 1)
    areas = np.bincount(labels.ravel(), minlength=count + 1)[1:].astype(np.float64)
    ys, xs = np.nonzero(labels)
    of = labels[ys, xs]
    # Centroids are rounded in whole-Image coordinates, as in the reference:
    # half-to-even rounding depends on the absolute position.
    y = np.rint(np.bincount(of, ys + origin[0], count + 1)[ids] / areas).astype(int) - origin[0]
    x = np.rint(np.bincount(of, xs + origin[1], count + 1)[ids] / areas).astype(int) - origin[1]
    return float(np.average(to_nucleus[y, x], weights=areas))


def pair_metrics(
    cells: np.ndarray,
    intensities: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    pair: tuple[str, str],
) -> dict[int, Row]:
    """Per Cell ID, colocalization of a Marker pair: IoU of the two masks, and
    Pearson/Spearman of the filtered intensities (raw x mask) over the whole
    Cell. IoU is None if neither Marker is present; the correlations are None
    if either filtered intensity is constant in the Cell."""
    a, b = pair
    result: dict[int, Row] = {}
    for index, region in enumerate(ndimage.find_objects(cells)):
        if region is None:
            continue
        cell = cells[region] == index + 1
        in_a, in_b = masks[a][region][cell], masks[b][region][cell]
        union = np.count_nonzero(in_a | in_b)
        pearson, spearman = _correlation(
            intensities[a][region][cell].astype(np.float64) * in_a,
            intensities[b][region][cell].astype(np.float64) * in_b,
        )
        result[index + 1] = {
            f"IoU_{a}_{b}": np.count_nonzero(in_a & in_b) / union if union else None,
            f"Pearson_{a}_{b}": pearson,
            f"Spearman_{a}_{b}": spearman,
        }
    return result


def _correlation(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    if x.size < 2 or x.min() == x.max() or y.min() == y.max():
        return None, None
    return float(stats.pearsonr(x, y).statistic), float(stats.spearmanr(x, y).statistic)


def ratio_metric(row: Row, pair: tuple[str, str]) -> Row:
    """`ratio_<A>_<B>`: mean of A over mean of B, None if B's mean is 0."""
    a, b = pair
    mean_b = row[f"mean_{b}"]
    return {f"ratio_{a}_{b}": row[f"mean_{a}"] / mean_b if mean_b else None}


def swap_pair(row: Row, pair: tuple[str, str]) -> Row:
    """The row with its pair columns for (A, B) replaced by those for (B, A).
    Only the ratio's value changes; the colocalization metrics are symmetric."""
    a, b = pair
    swapped = dict(row)
    for metric in ("IoU", "Pearson", "Spearman"):
        swapped[f"{metric}_{b}_{a}"] = swapped.pop(f"{metric}_{a}_{b}")
    del swapped[f"ratio_{a}_{b}"]
    swapped.update(ratio_metric(row, (b, a)))
    return swapped
