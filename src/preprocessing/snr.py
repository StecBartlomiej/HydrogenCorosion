from __future__ import annotations

import numpy as np


def compute_snr(roi_cube: np.ndarray):
    """Per-band SNR from a spatially homogeneous ROI: treats the pixel-to-pixel
    spread within the ROI as noise, band mean as signal. Returns (mean, std, db)
    per band, each shape (bands,)."""
    pixels = roi_cube.reshape(-1, roi_cube.shape[2])
    mean = pixels.mean(axis=0)
    std = pixels.std(axis=0)
    ratio = np.divide(mean, std, out=np.full_like(mean, np.inf), where=std > 0)
    db = 20 * np.log10(ratio)
    return mean, std, db


def flag_bad_bands(db: np.ndarray, threshold_db: float) -> np.ndarray:
    return np.asarray(db) < threshold_db
