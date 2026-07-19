from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from src.viz.false_color import false_color


def _save(save_path: str, filename: str):
    plt.savefig(save_path + filename, bbox_inches='tight')
    plt.close()


def plot_false_color(cube, save_path, filename="PCA_false_color.png"):
    plt.imshow(false_color(cube))
    _save(save_path, filename)


def plot_spectra(
    wavelengths,
    E: Optional[np.ndarray],
    ref_dataset,
    xlim,
    save_path: str,
    filename: str,
    show_endmembers: bool = True,
    show_refs: bool = True,
):
    """Generalizes the endmembers/references overlay plots (previously three
    near-identical blocks: endmembers+refs, endmembers only, refs only)."""
    if show_endmembers:
        for i in range(E.shape[1]):
            plt.plot(wavelengths, E[:, i], label=f"{i+1}")
    if show_refs:
        for ref_sample in ref_dataset.iter_samples():
            plt.plot(ref_sample.x, ref_sample.y, '--', label=ref_sample.name)
    plt.legend(loc='best')
    plt.xlim(xlim)
    _save(save_path, filename)


def plot_2d_projection(
    pixels_2d: np.ndarray,
    endmembers_2d: np.ndarray,
    save_path: str,
    filename: str,
    title: str = "2D projection",
    ref_points: Optional[dict] = None,
):
    """Generalizes the MNF-2D / PCA-2D scatter plots: all pixels (blue),
    chosen endmembers (red X), optionally named reference points (green *)."""
    plt.scatter(pixels_2d[:, 0], pixels_2d[:, 1], c='blue', s=40)
    plt.scatter(endmembers_2d[:, 0], endmembers_2d[:, 1], c='red', marker='X', s=200, alpha=0.8)
    if ref_points:
        for point in ref_points.values():
            plt.scatter(point[0], point[1], c='green', marker='*', s=200)
    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    _save(save_path, filename)
