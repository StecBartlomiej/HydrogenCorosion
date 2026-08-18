import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import config
from src.io import dataset as ds
from src.detection.spectral_angle import sam_map, l2_map
from src.viz.spectral_plots import plot_false_color, plot_similarity_map

# Searches for one or more saved reference spectra (2-column CSVs: wavelength,
# reflectance - e.g. the endmember_N.csv files written by
# 02_endmember_extraction.py) across every sample in the dataset manifest.
# Kept separate from extraction so different candidate reference spectra can
# be tried here without re-running VCA each time.

# label -> path to a reference spectrum CSV. Add more entries to compare
# other candidates in the same run.
REFERENCE_SPECTRA = {
    "CaOH": "outputs/references/small_N1_down_2026-04-10_16-11-28/endmember_1.csv",
}

SAM_THRESHOLD_DEG = 10.0  # rough "counts as a match" cutoff for the summary stats


def load_reference_spectrum(path, target_wavelengths):
    target_wavelengths = np.asarray(target_wavelengths)
    df = pd.read_csv(path)
    wl, y = df["wavelength"].to_numpy(), df["reflectance"].to_numpy()
    if wl.shape != target_wavelengths.shape or not np.allclose(wl, target_wavelengths):
        y = np.interp(target_wavelengths, wl, y)
    return y

def plot_reference_spectrum(name, path, save_dir):
    df = pd.read_csv(path)
    wl = df["wavelength"].to_numpy()
    y = df["reflectance"].to_numpy()

    plt.figure()
    plt.plot(wl, y)
    plt.xlabel("Wavelength")
    plt.ylabel("Reflectance")
    plt.title(f"Reference spectrum {name}")
    plt.tight_layout()

    save_path = os.path.join(figures_root, f"{name}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()


if __name__ == '__main__':
    _paths = config.load_paths()

    figures_root = os.path.join(_paths["outputs_root"], "figures", "03_reference_spectrum_search") + "/"
    results_root = os.path.join(_paths["outputs_root"], "results", "03_reference_spectrum_search") + "/"
    os.makedirs(results_root, exist_ok=True)

    data_loader = ds.DataLoader()

    for name, path in REFERENCE_SPECTRA.items():
        plot_reference_spectrum(name, path, figures_root)

    for ref_name, ref_path in REFERENCE_SPECTRA.items():
        print(ref_name)
        ref_save_root = figures_root + ref_name + "/"
        rows = []

        for name, label in data_loader.iter_samples():
            print(" ", name)
            save_path = ref_save_root + name + "/"
            os.makedirs(save_path, exist_ok=True)

            cube = data_loader.load_cube(name)
            wavelengths = data_loader.get_wavelengths(name)
            ref_spectrum = load_reference_spectrum(ref_path, wavelengths)

            sam = sam_map(cube, ref_spectrum)
            l2 = l2_map(cube, ref_spectrum)

            plot_false_color(cube, save_path)
            plot_similarity_map(sam, save_path, "sam_map.png", title=f"SAM to {ref_name} (deg)")
            plot_similarity_map(l2, save_path, "l2_map.png", title=f"L2 distance to {ref_name}")

            rows.append({
                "sample": name,
                "label": label.name,
                "min_sam_deg": float(sam.min()),
                "mean_sam_deg": float(sam.mean()),
                "pct_pixels_below_threshold": float(np.mean(sam < SAM_THRESHOLD_DEG) * 100),
                "min_l2": float(l2.min()),
                "mean_l2": float(l2.mean()),
            })

        summary = pd.DataFrame(rows).sort_values("min_sam_deg")
        summary.to_csv(results_root + f"{ref_name}_match_summary.csv", index=False)
        print(summary.to_string(index=False))
