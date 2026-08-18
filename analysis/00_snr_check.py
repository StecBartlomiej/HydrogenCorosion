import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os

import cv2
import numpy as np

from src import config
from src.common.hcube import HCube
from src.io import dataset as ds
from src.io.results import write_text
from src.pipeline import run_steps
from src.preprocessing.snr import compute_snr, flag_bad_bands
from src.viz.false_color import false_color
from src.viz.spectral_plots import plot_snr

# Standalone SNR / bad-band check: manually select one spatially homogeneous
# ROI per sample (cv2.selectROI, like scripts/label_ref_rois.py), compute
# mean/std per band over that ROI to get an SNR-vs-wavelength curve, and flag
# bands that fall below a threshold. Deliberately does NOT import from
# src/steps.py - these step functions are specific to this check and have no
# business in the shared step library every other analysis/00_*.py imports.


def step_compute_snr(ctx):
    mean, std, db = compute_snr(ctx["roi_cube"].as_hwb().data)
    ctx["snr_result"] = {"mean": mean, "std": std, "db": db}


def step_plot_snr(ctx):
    plot_snr(ctx["wavelengths"], ctx["snr_result"]["db"], ctx["snr_threshold_db"],
              ctx["save_path"], "snr_vs_wavelength.png", title=f"SNR vs wavelength - {ctx['name']}")


def step_write_snr_report(ctx):
    wavelengths = ctx["wavelengths"]
    mean, std, db = ctx["snr_result"]["mean"], ctx["snr_result"]["std"], ctx["snr_result"]["db"]
    bad = flag_bad_bands(db, ctx["snr_threshold_db"])

    lines = [
        f"band {i:3d}  {wl:7.1f} nm   mean={m:.4f}  std={s:.4f}  SNR={d:7.2f} dB"
        + ("  <-- BELOW THRESHOLD" if b else "")
        for i, (wl, m, s, d, b) in enumerate(zip(wavelengths, mean, std, db, bad))
    ]
    lines.append("")
    lines.append(f"Flagged {int(bad.sum())} / {len(bad)} bands below {ctx['snr_threshold_db']} dB")

    write_text(ctx["save_path"] + "snr_report.txt", "\n".join(lines))


STEPS = [
    step_compute_snr,
    step_plot_snr,
    step_write_snr_report,
]


def select_roi(name, cube, roi_json_path):
    # if roi_json_path.exists():
    #     with open(roi_json_path) as f:
    #         return json.load(f)

    preview = (false_color(cube) * 255).astype(np.uint8)
    preview = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)

    x, y, w, h = cv2.selectROI(name, preview, showCrosshair=True)
    cv2.destroyAllWindows()

    if w == 0 or h == 0:
        return None

    roi = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
    with open(roi_json_path, "w") as f:
        json.dump(roi, f, indent=2)

    return roi


if __name__ == '__main__':
    _paths = config.load_paths()
    _processing = config.load_processing()

    main_folder = os.path.join(_paths["outputs_root"], "figures", "00_snr_check") + "/"
    os.makedirs(main_folder, exist_ok=True)

    threshold_db = _processing["snr"]["threshold_db"]

    data_loader = ds.DataLoader()

    all_db = []
    wavelengths = None

    for name, label in data_loader.iter_samples():
        print(name)
        save_path = main_folder + name + "/"
        os.makedirs(save_path, exist_ok=True)

        cube = data_loader.load_full_cube(name)
        roi = select_roi(name, cube, Path(save_path + "snr_roi.json"))
        if roi is None:
            print(f"  {name}: empty selection, skipping")
            continue

        roi_cube = cube[roi["y"]:roi["y"] + roi["h"], roi["x"]:roi["x"] + roi["w"], :]
        wavelengths = data_loader.get_wavelengths(name)

        ctx = {
            "name": name,
            "label": label,
            "roi_cube": HCube.from_hwb(roi_cube),
            "wavelengths": wavelengths,
            "save_path": save_path,
            "snr_threshold_db": threshold_db,
        }

        run_steps(ctx, STEPS)
        all_db.append(ctx["snr_result"]["db"])

    if all_db and wavelengths is not None:
        all_db = np.array(all_db)
        mean_db = all_db.mean(axis=0)
        min_db = all_db.min(axis=0)
        bad = flag_bad_bands(mean_db, threshold_db)

        plot_snr(wavelengths, mean_db, threshold_db, main_folder, "snr_vs_wavelength_mean.png",
                  title="Mean SNR across all samples")

        lines = [
            f"band {i:3d}  {wl:7.1f} nm   mean={mdb:7.2f} dB  worst_case={wdb:7.2f} dB"
            + ("  <-- BELOW THRESHOLD" if b else "")
            for i, (wl, mdb, wdb, b) in enumerate(zip(wavelengths, mean_db, min_db, bad))
        ]
        lines.append("")
        lines.append(f"Flagged {int(bad.sum())} / {len(bad)} bands below {threshold_db} dB (mean across samples)")
        lines.append("Bad band indices: " + ", ".join(str(i) for i, b in enumerate(bad) if b))

        write_text(main_folder + "bad_bands_report.txt", "\n".join(lines))
        print(f"\nFlagged {int(bad.sum())} / {len(bad)} bands below {threshold_db} dB - see {main_folder}bad_bands_report.txt")
