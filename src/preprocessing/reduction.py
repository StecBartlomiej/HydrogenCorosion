from __future__ import annotations

from typing import Optional

import numpy as np
from pysptools.noise import MNF
from sklearn.decomposition import PCA, TruncatedSVD


def reduce_mnf(cube: np.ndarray, n_components: int):
    """Minimum Noise Fraction transform. Returns (H,W,n_components) plus the
    fitted transform object, needed downstream for its own plot_components()."""
    mnf_transform = MNF()
    mnf_transform.apply(cube)
    reduced = mnf_transform.get_components(n_components)
    return reduced, mnf_transform


def reduce_pca(cube: np.ndarray, n_components: int):
    h, w, b = cube.shape
    X = cube.reshape(-1, b)
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(X).reshape(h, w, n_components)
    return reduced, pca


def reduce_svd(cube: np.ndarray, n_components: int):
    """Truncated SVD *without* mean-centering (unlike PCA) - a common cheap
    alternative when the mean spectrum itself is informative."""
    h, w, b = cube.shape
    X = cube.reshape(-1, b)
    svd = TruncatedSVD(n_components=n_components)
    reduced = svd.fit_transform(X).reshape(h, w, n_components)
    return reduced, svd


def reduce_none(cube: np.ndarray, n_components: Optional[int] = None):
    """Identity reducer: search for endmembers directly in the input cube."""
    return cube, None
