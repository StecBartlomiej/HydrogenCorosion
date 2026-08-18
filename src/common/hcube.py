from __future__ import annotations

from enum import Enum
from typing import Optional

import numpy as np


class Layout(Enum):
    HWB = "hwb"                              # [height, width, bands]
    SAMPLES_FEATURES = "samples_features"    # [n_samples, n_features] - sklearn convention
    FEATURES_SAMPLES = "features_samples"    # [n_features, n_samples] - pysptools/VCA convention


class HCube:
    """Wraps an ndarray together with the axis layout it is currently in.

    Works both for spatial pixel cubes (created via `from_hwb`, convertible
    back to HWB) and for orientation-only matrices like the endmember matrix
    `E` (no spatial shape, `as_hwb()` is unavailable).
    """

    def __init__(self, data: np.ndarray, layout: Layout, spatial_shape: Optional[tuple[int, int]] = None):
        self._data = data
        self._layout = layout
        self._spatial_shape = spatial_shape

    @classmethod
    def from_hwb(cls, cube: np.ndarray) -> "HCube":
        h, w, _ = cube.shape
        return cls(cube, Layout.HWB, spatial_shape=(h, w))

    @property
    def data(self) -> np.ndarray:
        return self._data

    @property
    def layout(self) -> Layout:
        return self._layout

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    @property
    def n_bands(self) -> int:
        """
        Returns bands or features 
        """
        if self._layout is Layout.HWB:
            return self._data.shape[2]
        if self._layout is Layout.SAMPLES_FEATURES:
            return self._data.shape[1]
        return self._data.shape[0]  # FEATURES_SAMPLES

    def as_hwb(self) -> "HCube":
        if self._layout is Layout.HWB:
            return self
        if self._spatial_shape is None:
            raise ValueError("cannot restore HWB layout - no spatial shape recorded")
        h, w = self._spatial_shape
        flat = self.as_samples_features().data
        return HCube(flat.reshape(h, w, -1), Layout.HWB, spatial_shape=(h, w))

    def as_samples_features(self) -> "HCube":
        if self._layout is Layout.SAMPLES_FEATURES:
            return self
        if self._layout is Layout.HWB:
            h, w, b = self._data.shape
            return HCube(self._data.reshape(h * w, b), Layout.SAMPLES_FEATURES, self._spatial_shape)
        return HCube(self._data.T, Layout.SAMPLES_FEATURES, self._spatial_shape)  # FEATURES_SAMPLES

    def as_features_samples(self) -> "HCube":
        if self._layout is Layout.FEATURES_SAMPLES:
            return self
        return HCube(self.as_samples_features().data.T, Layout.FEATURES_SAMPLES, self._spatial_shape)

    def __repr__(self) -> str:
        return f"HCube(layout={self._layout.value}, shape={self._data.shape})"
