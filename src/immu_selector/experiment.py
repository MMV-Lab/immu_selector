"""Scanning an Experiment directory and loading Images with their Segmentations."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile

from immu_selector.naming import (
    NUCLEAR_STAIN,
    ImageName,
    ImageNameError,
    channel_segmentation,
    is_segmentation,
    is_tiff,
    label_segmentation,
    parse_image_name,
)


@dataclass(frozen=True)
class ImageEntry:
    """One Image in the Experiment and the Segmentation files found for it."""

    path: Path
    name: ImageName
    channel_masks: dict[int, Path]
    cell_labels: Path | None
    nucleus_labels: Path | None = None

    @property
    def image_id(self) -> str:
        return self.name.image_id

    def marker_channels(self) -> dict[str, int]:
        """Marker name -> channel index. A channel is a Marker if it isn't the
        Nuclear stain and has its own `_ch<N>_<name>` Segmentation."""
        return {
            channel: index
            for index, channel in enumerate(self.name.channels)
            if channel != NUCLEAR_STAIN and index in self.channel_masks
        }


@dataclass
class Experiment:
    directory: Path
    images: list[ImageEntry]
    warnings: list[str] = field(default_factory=list)

    def selectable_markers(self) -> list[str]:
        markers = {marker for image in self.images for marker in image.marker_channels()}
        return sorted(markers, key=str.lower)

    def partners(self, marker: str) -> list[str]:
        """Markers that share at least one Image with `marker`."""
        together: set[str] = set()
        for image in self.images:
            markers = image.marker_channels()
            if marker in markers:
                together.update(markers)
        return sorted(together - {marker}, key=str.lower)


def find_experiments(root: Path) -> list[Path]:
    """Every directory at or below `root` that directly contains an Image,
    sorted by path. Hidden directories are ignored."""
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(root)
    found: list[Path] = []
    for current, subdirs, files in os.walk(root):
        subdirs[:] = [d for d in subdirs if not d.startswith(".")]
        if any(_is_image(Path(name)) for name in files):
            found.append(Path(current))
    return sorted(found, key=lambda p: str(p).lower())


def _is_image(path: Path) -> bool:
    if not is_tiff(path) or is_segmentation(path.stem):
        return False
    try:
        parse_image_name(path.stem)
    except ImageNameError:
        return False
    return True


def scan_experiment(directory: Path) -> Experiment:
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(directory)

    files = sorted(
        (p for p in directory.iterdir() if p.is_file() and is_tiff(p)),
        key=lambda p: p.name.lower(),
    )
    masks: dict[str, dict[int, tuple[str | None, Path]]] = {}
    labels: dict[tuple[str, str], Path] = {}
    image_files: list[Path] = []
    warnings: list[str] = []
    for path in files:
        stem = path.stem
        if (hit := channel_segmentation(stem)) is not None:
            image_id, index, channel = hit
            if index in masks.get(image_id, {}):
                used = masks[image_id][index][1].name
                warnings.append(f"ignored {path.name}: {used} is used for the same channel")
                continue
            masks.setdefault(image_id, {})[index] = (channel, path)
        elif (label := label_segmentation(stem)) is not None:
            if label in labels:
                warnings.append(f"ignored {path.name}: {labels[label].name} is used instead")
                continue
            labels[label] = path
        else:
            image_files.append(path)

    images: list[ImageEntry] = []
    seen: set[str] = set()
    for path in image_files:
        try:
            name = parse_image_name(path.stem)
        except ImageNameError as exc:
            warnings.append(f"skipped {path.name}: {exc}")
            continue
        if name.image_id in seen:
            warnings.append(f"skipped {path.name}: duplicate Image ID {name.image_id!r}")
            continue
        seen.add(name.image_id)
        if name.hyphen_missing:
            warnings.append(
                f"{path.name}: no '-' before the replicate number, "
                f"read as Group {name.group!r}, Replicate {name.replicate}"
            )
        channel_masks: dict[int, Path] = {}
        for index, (channel, mask_path) in masks.get(name.image_id, {}).items():
            expected = name.channels[index] if index < len(name.channels) else None
            if expected is None or channel not in (None, expected):
                warnings.append(
                    f"ignored {mask_path.name}: channel {index} of {path.name} is "
                    f"{expected or 'not in its name'}"
                )
                continue
            channel_masks[index] = mask_path
        images.append(
            ImageEntry(
                path=path,
                name=name,
                channel_masks=channel_masks,
                cell_labels=labels.get((name.image_id, "cell")),
                nucleus_labels=labels.get((name.image_id, "nucleus")),
            )
        )
    return Experiment(directory=directory, images=images, warnings=warnings)


def read_2d(path: Path) -> np.ndarray:
    """A Segmentation, always with an integer type."""
    array = _read_tiff(path)
    if array.ndim != 2:
        raise ValueError(f"{path.name}: expected a 2D Segmentation, got shape {array.shape}")
    if array.dtype.kind not in "biu":
        labels = array.astype(np.int32)
        if not np.array_equal(labels, array):
            raise ValueError(f"{path.name}: a Segmentation must hold whole numbers")
        return labels
    return array


def _read_tiff(path: Path) -> np.ndarray:
    try:
        return np.asarray(tifffile.imread(path))
    except (OSError, MemoryError):
        raise
    except Exception as exc:  # tifffile and its codecs raise many types
        raise ValueError(f"{path.name} can't be read: {exc}") from exc


def read_channels(entry: ImageEntry) -> np.ndarray:
    """The Image as (channel, y, x), checked against its channel list."""
    array = _read_tiff(entry.path)
    n = len(entry.name.channels)
    if array.ndim == 2 and n == 1:
        array = array[np.newaxis]
    if array.ndim != 3:
        raise ValueError(f"{entry.path.name}: expected a 2D multichannel Image, got shape {array.shape}")
    if array.shape[0] != n and array.shape[-1] == n:
        array = np.moveaxis(array, -1, 0)
    if array.shape[0] != n:
        raise ValueError(
            f"{entry.path.name}: name lists {n} channel(s) but the file has shape {array.shape}"
        )
    return array


_UM_PER_UNIT = {"µm": 1.0, "μm": 1.0, "um": 1.0, "nm": 1e-3, "mm": 1e3}


def read_pixel_size_um(path: Path) -> float:
    """Lateral pixel size (um) from the OME metadata; x and y are averaged."""
    with tifffile.TiffFile(path) as tif:
        ome = tif.ome_metadata
    try:
        pixels = ET.fromstring(ome).find(".//{*}Pixels") if ome else None
    except ET.ParseError as exc:
        raise ValueError(f"{path.name}: unreadable metadata") from exc
    sizes = []
    for axis in "XY":
        value = None if pixels is None else pixels.get(f"PhysicalSize{axis}")
        if value is None:
            continue
        unit = pixels.get(f"PhysicalSize{axis}Unit", "µm")
        if unit not in _UM_PER_UNIT:
            raise ValueError(f"{path.name}: unknown pixel size unit {unit!r}")
        sizes.append(float(value) * _UM_PER_UNIT[unit])
    if not sizes or min(sizes) <= 0:
        raise ValueError(f"{path.name}: no pixel size in its metadata")
    return sum(sizes) / len(sizes)


@dataclass
class LoadedImage:
    """One Image's arrays needed for the Current selection, all (y, x)."""

    entry: ImageEntry
    intensities: dict[str, np.ndarray]
    masks: dict[str, np.ndarray]
    cells: np.ndarray
    nuclei: np.ndarray | None
    pixel_size_um: float | None
    warnings: list[str]


def load_image(entry: ImageEntry, markers: tuple[str, ...]) -> LoadedImage:
    """Load the channels, masks and cell labels of `markers` for one Image.
    Raises ValueError/FileNotFoundError when something it needs is missing."""
    channel_of = entry.marker_channels()
    missing = [m for m in markers if m not in channel_of]
    if missing:
        raise ValueError(f"{entry.image_id}: no mask for {', '.join(missing)}")
    if entry.cell_labels is None:
        raise FileNotFoundError(f"{entry.image_id}: missing {entry.image_id}_cell")

    channels = read_channels(entry)
    shape = channels.shape[1:]
    cells = read_2d(entry.cell_labels)
    if cells.shape != shape:
        raise ValueError(f"{entry.image_id}: cell labels {cells.shape} vs Image {shape}")

    intensities: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    for marker in markers:
        index = channel_of[marker]
        mask = read_2d(entry.channel_masks[index])
        if mask.shape != shape:
            raise ValueError(f"{entry.image_id}: {marker} mask {mask.shape} vs Image {shape}")
        intensities[marker] = channels[index]
        masks[marker] = mask > 0

    # Without Nucleus labels or a pixel size only the distance is lost, so the
    # Image is still loaded.
    warnings: list[str] = []
    if not cells.any():
        warnings.append(f"{entry.image_id}: {entry.cell_labels.name} contains no Cells")
    if NUCLEAR_STAIN not in entry.name.channels:
        warnings.append(f"{entry.image_id}: no {NUCLEAR_STAIN} channel to show")
    nuclei = None
    if entry.nucleus_labels is None:
        warnings.append(f"{entry.image_id}: missing {entry.image_id}_nucleus, no nucleus distance")
    else:
        nuclei = read_2d(entry.nucleus_labels)
        if nuclei.shape != shape:
            raise ValueError(f"{entry.image_id}: nucleus labels {nuclei.shape} vs Image {shape}")
    pixel_size_um = None
    try:
        pixel_size_um = read_pixel_size_um(entry.path)
    except ValueError as exc:
        warnings.append(f"{exc}, no nucleus distance")

    return LoadedImage(
        entry=entry,
        intensities=intensities,
        masks=masks,
        cells=cells,
        nuclei=nuclei,
        pixel_size_um=pixel_size_um,
        warnings=warnings,
    )
