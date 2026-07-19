from __future__ import annotations

from typing import Optional

import numpy as np
from pysptools.eea import NFINDR as _NFINDR

from src.unmixing.vca import vca


def endmembers_from_indices(cube: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Map pixel indices (into a flattened cube) to band-space endmember
    spectra. Shared by every extractor so E always means the same thing:
    (n_bands, n_endmembers)."""
    h, w, b = cube.shape
    flat = cube.reshape(h * w, b)
    return flat[idx, :].T


def vca_extract(search_cube: np.ndarray, n_endmembers: int, snr_input: float = 0):
    """search_cube: (H,W,k) reduced (or raw) cube to search for pure pixels in.
    Returns (idx, info) - idx are pixel indices into the flattened search_cube."""
    h, w, k = search_cube.shape
    search_flat = search_cube.reshape(h * w, k).T
    _, idx, _ = vca(search_flat, n_endmembers, verbose=False, snr_input=snr_input)
    return idx, {}


def nfindr_extract(
    base_cube: np.ndarray,
    n_endmembers: int,
    search_cube: Optional[np.ndarray] = None,
    maxit: Optional[int] = None,
):
    """base_cube: (H,W,B) cube the endmember spectra are drawn from.
    search_cube: (H,W, n_endmembers-1) transform used for the geometric
    search - pysptools' NFINDR requires exactly n_endmembers-1 components
    when a transform is supplied; None lets pysptools fall back to its own
    internal PCA.
    Returns (idx, info) - idx are pixel indices into the flattened base_cube,
    info carries the fitted NFINDR object (has its own .plot()).
    """
    if search_cube is not None and search_cube.shape[2] != n_endmembers - 1:
        raise ValueError(
            f"NFINDR requires a transform with n_endmembers-1={n_endmembers - 1} "
            f"components, got {search_cube.shape[2]}"
        )
    nfindr = _NFINDR()
    nfindr.extract(base_cube, n_endmembers, transform=search_cube, maxit=maxit)
    return nfindr.idx, {"nfindr": nfindr}
