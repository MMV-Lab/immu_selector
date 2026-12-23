"""Synthetic Experiment directories for tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile


class ExperimentBuilder:
    """Writes Images and Segmentations following the README naming rules."""

    def __init__(self, directory: Path):
        self.directory = directory

    def add_image(
        self,
        image_id: str,
        channels: dict[str, np.ndarray],
        *,
        masks: dict[str, np.ndarray] | None = None,
        cells: np.ndarray | None = None,
        nuclei: np.ndarray | None = None,
        pixel_size_um: float | None = 1.0,
    ) -> Path:
        """channels: name -> 2D intensity, in channel order. masks: Marker
        name -> 2D binary mask, written as `_ch<N>_<name>`. nuclei is written
        as `_nucleus`, cells as `_cell`."""
        names = list(channels)
        stack = np.stack([np.asarray(channels[n]) for n in names])
        path = self.directory / f"{image_id}_{'_'.join(names)}.tif"
        if pixel_size_um is None:
            tifffile.imwrite(path, stack, photometric="minisblack")
        else:
            tifffile.imwrite(
                path,
                stack,
                photometric="minisblack",
                ome=True,
                metadata={
                    "axes": "CYX",
                    "PhysicalSizeX": pixel_size_um,
                    "PhysicalSizeXUnit": "µm",
                    "PhysicalSizeY": pixel_size_um,
                    "PhysicalSizeYUnit": "µm",
                },
            )
        for name, mask in (masks or {}).items():
            tifffile.imwrite(
                self.directory / f"{image_id}_ch{names.index(name)}_{name}.tif",
                np.asarray(mask).astype(np.uint8),
            )
        if nuclei is not None:
            tifffile.imwrite(
                self.directory / f"{image_id}_nucleus.tif",
                np.asarray(nuclei).astype(np.uint16),
            )
        if cells is not None:
            tifffile.imwrite(self.directory / f"{image_id}_cell.tif", np.asarray(cells).astype(np.uint16))
        return path


@pytest.fixture
def experiment(tmp_path) -> ExperimentBuilder:
    return ExperimentBuilder(tmp_path)


def two_cells(shape=(4, 6)) -> np.ndarray:
    """Cell 1 = left half, cell 2 = right half."""
    cells = np.zeros(shape, dtype=np.uint16)
    cells[:, : shape[1] // 2] = 1
    cells[:, shape[1] // 2 :] = 2
    return cells
