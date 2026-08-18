from __future__ import annotations

import numpy as np
import pysptools.distance as distance


def sam_degrees(a: np.ndarray, b: np.ndarray) -> float:
    """Spectral Angle Mapper distance, in degrees."""
    return float(np.degrees(distance.SAM(a, b)))


def l2_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def sam_map(cube: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per-pixel Spectral Angle Mapper distance to `ref`, in degrees.
    cube: (H,W,B), ref: (B,). Returns (H,W)."""
    h, w, b = cube.shape
    flat = cube.reshape(-1, b)
    dot = flat @ ref
    norms = np.linalg.norm(flat, axis=1) * np.linalg.norm(ref)
    cos_angle = np.clip(dot / np.where(norms == 0, 1, norms), -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle)).reshape(h, w)


def l2_map(cube: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per-pixel Euclidean distance to `ref`. cube: (H,W,B), ref: (B,).
    Returns (H,W)."""
    h, w, b = cube.shape
    flat = cube.reshape(-1, b)
    return np.linalg.norm(flat - ref, axis=1).reshape(h, w)


def sad_report(E: np.ndarray, ref_dataset) -> str:
    """E: (n_bands, n_endmembers). One line per (endmember, reference) pair."""
    lines = []
    for i in range(E.shape[1]):
        for ref_sample in ref_dataset.iter_samples():
            angle = sam_degrees(E[:, i], ref_sample.y)
            lines.append(f"Endmember {i+1} to {ref_sample.name}: {angle:.3}\n")
    return "".join(lines)


def l2_report(E: np.ndarray, ref_dataset) -> str:
    lines = []
    for i in range(E.shape[1]):
        for ref_sample in ref_dataset.iter_samples():
            dist = l2_distance(E[:, i], ref_sample.y)
            lines.append(f"Endmember {i+1} to {ref_sample.name}: {dist}\n")
    return "".join(lines)
