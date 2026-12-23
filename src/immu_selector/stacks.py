"""Image stacks that hold no pixels: each plane is produced when it is shown."""

from __future__ import annotations

import math
import warnings
import zlib
from collections.abc import Callable
from functools import lru_cache

import numpy as np

from immu_selector.experiment import ImageEntry, read_channels

# Decoded planes kept per label stack, and Images kept per selection, so that
# redrawing and stepping back don't decode or read again.
CACHED_PLANES = 2
CACHED_IMAGES = 4


class PlaneStack:
    """A read-only (image, y, x) array whose planes come from `plane(index)`,
    zero-padded to `shape`. It supports what napari asks of layer data."""

    ndim = 3

    def __init__(self, shape: tuple[int, int, int], dtype, plane: Callable[[int], np.ndarray]):
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self._plane = plane

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key) -> np.ndarray:
        first, *rest = key if isinstance(key, tuple) else (key,)
        indices = np.arange(self.shape[0])[first]  # raises IndexError when outside
        if np.ndim(indices) == 0:
            return self._padded(int(indices))[tuple(rest)]
        planes = [self._padded(int(index))[tuple(rest)] for index in indices]
        return np.stack(planes) if planes else np.zeros((0, *self.shape[1:]), self.dtype)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        return self[:] if dtype is None else self[:].astype(dtype)

    def _padded(self, index: int) -> np.ndarray:
        plane = self._plane(index)
        if plane.shape == self.shape[1:] and plane.dtype == self.dtype:
            return plane
        out = np.zeros(self.shape[1:], self.dtype)
        out[: plane.shape[0], : plane.shape[1]] = plane
        return out


class PackedPlane:
    """A label plane or mask, compressed: these shrink about a hundredfold."""

    def __init__(self, plane: np.ndarray):
        self.shape, self.dtype = plane.shape, plane.dtype
        self._data = zlib.compress(np.ascontiguousarray(plane), 1)

    def unpack(self) -> np.ndarray:
        return np.frombuffer(zlib.decompress(self._data), self.dtype).reshape(self.shape)


def packed_stack(planes: list[PackedPlane], shape: tuple[int, int, int]) -> PlaneStack:
    dtype = np.result_type(*(p.dtype for p in planes)) if planes else np.uint8
    return PlaneStack(shape, dtype, lru_cache(CACHED_PLANES)(lambda index: planes[index].unpack()))


def channel_stacks(
    entries: list[ImageEntry], channels: list[str], shape: tuple[int, int, int], dtype
) -> dict[str, PlaneStack]:
    """One stack per named channel, read from the Image files when shown."""
    read = lru_cache(CACHED_IMAGES)(lambda index: read_channels(entries[index]))

    def plane(channel: str, index: int) -> np.ndarray:
        entry = entries[index]
        if channel not in entry.name.channels:  # only possible for the Nuclear stain
            return np.zeros((0, 0), dtype)
        try:
            image = read(index)
            if image.shape[1] > shape[1] or image.shape[2] > shape[2]:
                raise ValueError("the file has changed since it was loaded")
        except (OSError, ValueError) as exc:
            # Blank rather than raising: napari would keep showing the previous
            # Image as if it were this one. Not cached, so it is tried again.
            warnings.warn(f"{entry.path.name} can't be shown: {exc}", stacklevel=2)
            return np.zeros(shape[1:], dtype)
        return image[entry.name.channels.index(channel)]

    return {
        channel: PlaneStack(shape, dtype, lambda index, channel=channel: plane(channel, index))
        for channel in channels
    }
