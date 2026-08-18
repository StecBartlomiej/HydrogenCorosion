import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

import numpy as np
import pandas as pd

from src import config
from src.io import dataset as ds
from src.io.ref_dataset import RefSpectraLoader
from src.io.results import write_text
from src.preprocessing import transforms
from src.preprocessing.snr import compute_snr, flag_bad_bands
from src.stats.separability import compute_separability_table
from src.viz.spectral_plots import plot_separability_scores, plot_transform_ranking_bar

# Sweeps several spectral-preprocessing transforms (raw, L2-norm, SNV,
# continuum removal over two windows, 1st derivative at three smoothing
# widths, 2nd derivative) over both the pure-mineral reference library and a
# pixel sample from the main N/P/W dataset, scoring per-band class
# separability (Fisher ratio, ANOVA F-stat, Jeffries-Matusita distance) on
# each - to see which representation actually reveals structure vs. just
# brightness. Local step-specific functions only, not added to
# src/steps.py - see analysis/00_snr_check.py for the precedent on why.
# Not a per-sample ctx/run_steps pipeline either: this is a flat two-dataset
# comparison, not "same steps repeated per sample".

NARROW_WINDOW = (1300, 1550)
DERIV_WINDOWS = [5, 9, 15]
DERIV_POLYORDER = 2
DERIV2_WINDOW = 15
N_PIXELS_PER_IMAGE = 300
RANDOM_SEED = 0


def sample_image_pixels(cube: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    flat = cube.reshape(-1, cube.shape[2])
    if flat.shape[0] > n:
        idx = rng.choice(flat.shape[0], size=n, replace=False)
        flat = flat[idx]
    return flat


def build_image_class_pixels(data_loader: ds.DataLoader, n_per_image: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    chunks: dict[str, list[np.ndarray]] = {}
    for name, label in data_loader.iter_samples():
        cube = data_loader.load_cube(name)
        pixels = sample_image_pixels(cube, n_per_image, rng)
        chunks.setdefault(label.name, []).append(pixels)
    return {key: np.concatenate(parts, axis=0) for key, parts in chunks.items()}


def build_ref_class_pixels(ref_loader: RefSpectraLoader) -> dict[str, np.ndarray]:
    return {ref_type.value: pixels for ref_type, pixels in ref_loader.pixels_by_type().items()}


def compute_mean_image_snr_db(data_loader: ds.DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """Approximation: averages compute_snr over each sample's full existing
    ROI crop, not a manually-selected spatially-homogeneous sub-patch (that's
    what analysis/00_snr_check.py does deliberately, via interactive
    cv2.selectROI). May overstate noise somewhat, since std here also
    includes real spectral heterogeneity within the ROI, not just sensor
    noise - acceptable since this only annotates plots for context, it's not
    a hard gate."""
    all_db = []
    wavelengths = None
    for name, _ in data_loader.iter_samples():
        cube = data_loader.load_cube(name)
        wavelengths = data_loader.get_wavelengths(name)
        _, _, db = compute_snr(cube)
        all_db.append(db)
    return wavelengths, np.mean(all_db, axis=0)


def run_transform_sweep(
    classes: dict[str, np.ndarray],
    wavelengths: np.ndarray,
    registry: list[tuple[str, transforms.TransformFn]],
    dataset_name: str,
) -> pd.DataFrame:
    tables = []
    for name, fn in registry:
        transformed = {}
        wl_out = wavelengths
        for class_name, X in classes.items():
            X_t, wl_out = fn(wavelengths, X)
            transformed[class_name] = X_t
        table = compute_separability_table(transformed, wl_out)
        table["transform"] = name
        table["dataset"] = dataset_name
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def rank_transforms(results_df: pd.DataFrame) -> pd.DataFrame:
    return (
        results_df[results_df["transform"] != "raw"]
        .groupby(["transform", "dataset", "metric"])["score"]
        .mean()
        .reset_index()
        .sort_values("score", ascending=False)
    )


def align_to_full_grid(full_wavelengths: np.ndarray, sub_wavelengths: np.ndarray, sub_scores: np.ndarray) -> np.ndarray:
    """NaN-pads a shorter (e.g. continuum_narrow) per-band score array back
    onto the dataset's full wavelength grid, for plotting only."""
    aligned = np.full(full_wavelengths.shape, np.nan)
    positions = np.searchsorted(full_wavelengths, sub_wavelengths)
    aligned[positions] = sub_scores
    return aligned


if __name__ == "__main__":
    _paths = config.load_paths()
    _processing = config.load_processing()

    out_figures = os.path.join(_paths["outputs_root"], "figures", "01_transform_sweep") + "/"
    out_results = os.path.join(_paths["outputs_root"], "results") + "/"
    os.makedirs(out_figures, exist_ok=True)
    os.makedirs(out_results, exist_ok=True)

    registry = transforms.build_registry(
        narrow_window=NARROW_WINDOW,
        deriv_windows=DERIV_WINDOWS,
        polyorder=DERIV_POLYORDER,
        deriv2_window=DERIV2_WINDOW,
    )

    print("Loading reference mineral library...")
    ref_loader = RefSpectraLoader()
    ref_classes = build_ref_class_pixels(ref_loader)
    ref_wavelengths = np.asarray(ref_loader.get_wavelengths(next(iter(ref_loader.iter_samples()))[0]))
    ref_results = run_transform_sweep(ref_classes, ref_wavelengths, registry, "ref_library")

    print("Loading image sample pixels...")
    data_loader = ds.DataLoader()
    image_classes = build_image_class_pixels(data_loader, N_PIXELS_PER_IMAGE, RANDOM_SEED)
    image_wavelengths = np.asarray(data_loader.get_wavelengths(next(iter(data_loader.iter_samples()))[0]))
    image_results = run_transform_sweep(image_classes, image_wavelengths, registry, "image_sample")

    results_df = pd.concat([ref_results, image_results], ignore_index=True)
    results_df.to_csv(out_results + "transform_sweep_scores.csv", index=False)

    ranking = rank_transforms(results_df)
    ranking.to_csv(out_results + "transform_ranking.csv", index=False)
    plot_transform_ranking_bar(
        ranking, out_figures, "transform_ranking.png",
        title="Transform ranking (mean separability score, raw excluded)",
    )

    print("Computing mean image SNR for context annotation...")
    snr_wavelengths, mean_db = compute_mean_image_snr_db(data_loader)
    threshold_db = _processing["snr"]["threshold_db"]
    bad_bands = flag_bad_bands(mean_db, threshold_db)

    print("Plotting per-band separability scores...")
    for dataset_name, wavelengths_full in [("ref_library", ref_wavelengths), ("image_sample", image_wavelengths)]:
        subset = results_df[results_df["dataset"] == dataset_name]
        bad_for_plot = bad_bands if dataset_name == "image_sample" else None
        for metric in subset["metric"].unique():
            metric_subset = subset[subset["metric"] == metric]
            for class_pair in metric_subset["class_pair"].unique():
                pair_subset = metric_subset[metric_subset["class_pair"] == class_pair]
                scores_by_transform = {}
                for transform_name in pair_subset["transform"].unique():
                    row = pair_subset[pair_subset["transform"] == transform_name]
                    scores_by_transform[transform_name] = align_to_full_grid(
                        wavelengths_full, row["wavelength"].to_numpy(), row["score"].to_numpy()
                    )
                plot_separability_scores(
                    wavelengths_full, scores_by_transform, metric, out_figures,
                    f"{dataset_name}_{metric}_{class_pair}.png",
                    title=f"{dataset_name}: {metric} ({class_pair})",
                    bad_bands=bad_for_plot,
                )

    print("Writing summary report...")
    lines = ["Transform sweep ranking (mean per-band score, raw baseline excluded):", ""]
    for _, row in ranking.iterrows():
        lines.append(f"  {row['dataset']:14s} {row['metric']:8s} {row['transform']:16s} {row['score']:.4f}")
    lines.append("")
    lines.append(
        f"Bands below {threshold_db} dB SNR (image dataset, mean across samples): "
        f"{int(bad_bands.sum())} / {len(bad_bands)}"
    )
    write_text(out_results + "transform_sweep_summary.txt", "\n".join(lines))

    print(f"Done. Results in {out_results}, figures in {out_figures}")
