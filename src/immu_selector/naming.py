"""Parsing Image and Segmentation file names (see README, ADR 0001)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

NUCLEAR_STAIN = "DAPI"
TIFF_SUFFIXES = (".tif", ".tiff")

_REPLICATE = re.compile(r"^(?P<group>.+)-(?P<replicate>\d+)$")
# Fallback for a forgotten hyphen (`NC10`): all trailing digits are the Replicate.
_REPLICATE_NO_HYPHEN = re.compile(r"^(?P<group>.*\D)(?P<replicate>\d+)$")
_CHANNEL_SEGMENTATION = re.compile(r"^(?P<image_id>[^_]+)_ch(?P<index>\d+)$")
_CELL_SEGMENTATION = re.compile(r"^(?P<image_id>[^_]+)_cell$")


@dataclass(frozen=True)
class ImageName:
    image_id: str
    group: str
    replicate: int
    channels: tuple[str, ...]
    hyphen_missing: bool = False


class ImageNameError(ValueError):
    """An Image file name that doesn't follow the naming rule."""


def is_tiff(path: Path) -> bool:
    return path.suffix.lower() in TIFF_SUFFIXES


def channel_segmentation(stem: str) -> tuple[str, int] | None:
    """(Image ID, channel index) for `<Image ID>_ch<N>`, else None."""
    match = _CHANNEL_SEGMENTATION.match(stem)
    if match is None:
        return None
    return match["image_id"], int(match["index"])


def cell_segmentation(stem: str) -> str | None:
    """Image ID for `<Image ID>_cell`, else None."""
    match = _CELL_SEGMENTATION.match(stem)
    return None if match is None else match["image_id"]


def is_segmentation(stem: str) -> bool:
    return channel_segmentation(stem) is not None or cell_segmentation(stem) is not None


def parse_image_name(stem: str) -> ImageName:
    """`INFa-1_HBsAg_DQ-BSA_DAPI` -> Image ID `INFa-1`, Group `INFa`,
    Replicate 1, channels (HBsAg, DQ-BSA, DAPI). A missing hyphen before the
    Replicate is tolerated: `NC10` -> Group `NC`, Replicate 10."""
    image_id, sep, rest = stem.partition("_")
    if not sep or not rest:
        raise ImageNameError(f"{stem!r}: no channel list after the Image ID")
    channels = tuple(rest.split("_"))
    if any(not name for name in channels):
        raise ImageNameError(f"{stem!r}: empty channel name")
    match = _REPLICATE.match(image_id)
    hyphen_missing = match is None
    if match is None:
        match = _REPLICATE_NO_HYPHEN.match(image_id)
    if match is None:
        raise ImageNameError(f"{stem!r}: Image ID {image_id!r} has no trailing replicate number")
    return ImageName(
        image_id=image_id,
        group=match["group"],
        replicate=int(match["replicate"]),
        channels=channels,
        hyphen_missing=hyphen_missing,
    )
