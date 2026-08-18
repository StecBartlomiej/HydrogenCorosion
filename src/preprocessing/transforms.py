from __future__ import annotations

from functools import partial
from typing import Callable, Optional

import numpy as np

from src.preprocessing.derivatives import savgol_smooth_cube

# (wavelengths, X) -> (X_transformed, wavelengths_used). wavelengths_used
# differs from the input only for continuum removal restricted to a window.
TransformFn = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


def l2_normalize(X: np.ndarray) -> np.ndarray:
    """Divide each row (spectrum) by its own L2 norm."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return X / norms


def snv(X: np.ndarray) -> np.ndarray:
    """Standard Normal Variate: subtract each row's own mean, divide by its
    own std. Unlike l2_normalize, this also removes additive baseline shift."""
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    std = np.where(std == 0, 1.0, std)
    return (X - mean) / std


def _upper_hull_indices(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Indices (into x/y, ascending x order) of the points forming the upper
    convex hull - the envelope that bounds every point from above. Monotone
    chain scanned left-to-right: pop the previous point whenever the last
    three points don't turn clockwise (cross >= 0), which keeps peaks and
    discards dips."""
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]

    hull: list[int] = []
    for i in range(len(xs)):
        while len(hull) >= 2:
            x1, y1 = xs[hull[-2]], ys[hull[-2]]
            x2, y2 = xs[hull[-1]], ys[hull[-1]]
            cross = (x2 - x1) * (ys[i] - y1) - (y2 - y1) * (xs[i] - x1)
            if cross >= 0:
                hull.pop()
            else:
                break
        hull.append(i)

    return order[np.array(hull)]


def continuum_removal(
    wavelengths: np.ndarray, X: np.ndarray, wl_window: Optional[tuple[float, float]] = None
) -> tuple[np.ndarray, np.ndarray]:
    """Per row, fit the upper convex hull over (wavelength, reflectance) and
    divide the spectrum by the hull's interpolated value at each wavelength.
    If wl_window is given, both the hull fit and the output are restricted
    to that range - the returned wavelengths array is shorter in that case."""
    wavelengths = np.asarray(wavelengths, dtype=float)

    if wl_window is not None:
        lo, hi = wl_window
        mask = (wavelengths >= lo) & (wavelengths <= hi)
        wavelengths = wavelengths[mask]
        X = X[:, mask]

    out = np.empty_like(X, dtype=float)
    for i in range(X.shape[0]):
        spectrum = X[i]
        hull_idx = _upper_hull_indices(wavelengths, spectrum)
        continuum = np.interp(wavelengths, wavelengths[hull_idx], spectrum[hull_idx])
        continuum = np.where(continuum == 0, 1e-12, continuum)
        out[i] = spectrum / continuum

    return out, wavelengths


def _identity(wavelengths, X):
    return X, wavelengths


def _l2_normalize(wavelengths, X):
    return l2_normalize(X), wavelengths


def _snv(wavelengths, X):
    return snv(X), wavelengths


def _derivative(wavelengths, X, window_length, polyorder, deriv):
    delta = np.median(np.diff(wavelengths)) if deriv > 0 else 1.0
    smoothed = savgol_smooth_cube(
        X, window_length=window_length, polyorder=polyorder, deriv=deriv, delta=delta, axis=1
    )
    return smoothed, wavelengths


def build_registry(
    narrow_window: tuple[float, float],
    deriv_windows: list[int],
    polyorder: int,
    deriv2_window: int,
) -> list[tuple[str, TransformFn]]:
    """9 named (wavelengths, X) -> (X', wavelengths') variants: raw
    (baseline, excluded from the "winner" ranking downstream), l2_norm, snv,
    continuum_full, continuum_narrow, deriv1_w<N> for each window in
    deriv_windows, and deriv2."""
    registry: list[tuple[str, TransformFn]] = [
        ("raw", _identity),
        ("l2_norm", _l2_normalize),
        ("snv", _snv),
        ("continuum_full", lambda wl, X: continuum_removal(wl, X, wl_window=None)),
        ("continuum_narrow", lambda wl, X: continuum_removal(wl, X, wl_window=narrow_window)),
    ]
    for window_length in deriv_windows:
        registry.append((
            f"deriv1_w{window_length}",
            partial(_derivative, window_length=window_length, polyorder=polyorder, deriv=1),
        ))
    registry.append((
        "deriv2",
        partial(_derivative, window_length=deriv2_window, polyorder=polyorder, deriv=2),
    ))
    return registry
