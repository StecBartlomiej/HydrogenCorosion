from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.viz.false_color import false_color


def _save(save_path: str, filename: str):
    plt.savefig(save_path + filename, bbox_inches='tight')
    plt.close()


def plot_rgb(rgb: np.ndarray, save_path: str, filename: str, title: Optional[str] = None):
    plt.imshow(rgb)
    if title:
        plt.title(title)
    plt.axis('off')
    _save(save_path, filename)


def plot_false_color(cube, save_path, filename="PCA_false_color.png"):
    plot_rgb(false_color(cube), save_path, filename)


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


def plot_similarity_map(
    map_2d: np.ndarray,
    save_path: str,
    filename: str,
    title: Optional[str] = None,
    cmap: str = "viridis_r",
):
    """Heatmap of a per-pixel similarity/distance map (e.g. from
    src.detection.spectral_angle.sam_map/l2_map) - lower values (default
    colormap direction) mean a closer match to the reference spectrum."""
    fig, ax = plt.subplots()
    im = ax.imshow(map_2d, cmap=cmap)
    fig.colorbar(im, ax=ax)
    if title:
        ax.set_title(title)
    ax.axis('off')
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

def plot_snr(
    wavelengths,
    db: np.ndarray,
    threshold_db: float,
    save_path: str,
    filename: str,
    title: str = "SNR vs wavelength",
):
    wavelengths = np.asarray(wavelengths)
    db = np.asarray(db)
    bad = db < threshold_db

    plt.plot(wavelengths, db, c='blue')
    plt.scatter(wavelengths[bad], db[bad], c='red', s=20, zorder=3, label="below threshold")
    plt.axhline(threshold_db, color='gray', linestyle='--', label=f"threshold ({threshold_db} dB)")
    plt.title(title)
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("SNR (dB)")
    plt.legend(loc='best')
    _save(save_path, filename)


def plot_separability_scores(
    wavelengths,
    scores: dict[str, np.ndarray],
    metric_name: str,
    save_path: str,
    filename: str,
    title: Optional[str] = None,
    bad_bands: Optional[np.ndarray] = None,
):
    """One line per transform variant, all sharing `wavelengths` - values
    must already be aligned to it (see align_to_full_grid for variants like
    continuum_narrow that cover a shorter sub-range). If given, bad_bands
    (boolean mask over wavelengths, from src.preprocessing.snr.flag_bad_bands)
    lightly shades bands below the SNR threshold for context."""
    wavelengths = np.asarray(wavelengths)

    if bad_bands is not None:
        bad_bands = np.asarray(bad_bands)
        band_width = np.median(np.diff(wavelengths)) if len(wavelengths) > 1 else 1.0
        first_bad = np.argmax(bad_bands) if bad_bands.any() else None
        for i, is_bad in enumerate(bad_bands):
            if is_bad:
                plt.axvspan(
                    wavelengths[i] - band_width / 2, wavelengths[i] + band_width / 2,
                    color='red', alpha=0.08, zorder=0,
                    label="below SNR threshold" if i == first_bad else None,
                )

    for name, values in scores.items():
        plt.plot(wavelengths, values, label=name)

    plt.title(title or f"{metric_name} separability vs wavelength")
    plt.xlabel("Wavelength (nm)")
    plt.ylabel(metric_name)
    plt.legend(loc='best', fontsize='small')
    _save(save_path, filename)


def plot_transform_ranking_bar(
    ranking_df: pd.DataFrame,
    save_path: str,
    filename: str,
    title: Optional[str] = None,
):
    """Grouped bar chart ranking transforms by mean separability score.
    ranking_df columns: transform, dataset, metric, score. One subplot per
    metric, bars grouped by transform with one bar per dataset."""
    metrics = sorted(ranking_df['metric'].unique())
    datasets = sorted(ranking_df['dataset'].unique())
    fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 4 * len(metrics)), squeeze=False)

    for ax, metric in zip(axes[:, 0], metrics):
        sub = ranking_df[ranking_df['metric'] == metric]
        transforms = sorted(sub['transform'].unique())
        x = np.arange(len(transforms))
        width = 0.8 / max(len(datasets), 1)

        for j, dataset in enumerate(datasets):
            values = [
                sub.loc[(sub['transform'] == t) & (sub['dataset'] == dataset), 'score'].mean()
                for t in transforms
            ]
            ax.bar(x + j * width, values, width=width, label=dataset)

        ax.set_xticks(x + width * (len(datasets) - 1) / 2)
        ax.set_xticklabels(transforms, rotation=45, ha='right')
        ax.set_ylabel(metric)
        ax.legend(loc='best', fontsize='small')

    if title:
        fig.suptitle(title)
    plt.tight_layout()
    _save(save_path, filename)


def plot_2d_clusters(
    pixels_2d: np.ndarray,
    centers: np.ndarray,
    labels: np.ndarray,
    save_path: str,
    filename: str,
    title: str = "2D cluster projection",
    ref_points: Optional[dict] = None,
):
    plt.scatter(pixels_2d[:, 0], pixels_2d[:, 1], c=labels, s=40)
    plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='X', s=200, alpha=0.8)
    if ref_points:
        for point in ref_points.values():
            plt.scatter(point[0], point[1], c='green', marker='*', s=200)
    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    _save(save_path, filename)
