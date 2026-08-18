import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

from src import config
from src.common.hcube import HCube
from src.io import dataset as ds
from src.io.reference_csv import DataLoader as ImgRefDataset
from src.io.results import write_endmember_spectra
from src.pipeline import run_steps
import src.steps as steps

# Extracts VCA endmembers from a single named sample so a candidate CaOH
# spectrum can be picked out by eye/distance-to-known-minerals, then reused
# as a reference spectrum by 03_reference_spectrum_search.py. Two stages are
# kept in separate files on purpose: extraction is slow-ish and only needs
# to run once, while matching should be re-runnable against many different
# candidate reference spectra without repeating it.

SAMPLE_NAME = "small_N1_down_2026-04-10_16-11-28"
N_ENDMEMBERS = 3  # hardcoded rather than config-driven - this is a one-off
                   # diagnostic run, not part of the per-label pipeline.

STEPS = [
    steps.step_false_color,
    steps.step_reduce_mnf,
    steps.step_plot_mnf_components,
    steps.step_extract_vca,
    steps.step_plot_search_space_2d,
    steps.step_endmembers,
    steps.step_plot_spectra,
    steps.step_write_distance_reports,
    steps.step_plot_pca_2d,
]


if __name__ == '__main__':
    img_ref_dataset = ImgRefDataset()

    _paths = config.load_paths()
    _processing = config.load_processing()
    _spectral = config.load_spectral_ranges()

    main_folder = os.path.join(_paths["outputs_root"], "figures", "02_endmember_extraction") + "/"
    ref_folder = os.path.join(_paths["outputs_root"], "references") + "/"

    data_loader = ds.DataLoader()
    label = data_loader.get_label(SAMPLE_NAME)

    save_path = main_folder + SAMPLE_NAME + "/"
    os.makedirs(save_path, exist_ok=True)

    ref_save_path = ref_folder + SAMPLE_NAME + "/"
    os.makedirs(ref_save_path, exist_ok=True)

    print(SAMPLE_NAME)

    ctx = {
        "name": SAMPLE_NAME,
        "label": label,
        "cube": HCube.from_hwb(data_loader.load_cube(SAMPLE_NAME)),
        "wavelengths": data_loader.get_wavelengths(SAMPLE_NAME),
        "save_path": save_path,
        "img_ref_dataset": img_ref_dataset,
        "xlim": _spectral["wavelength_display_range"],
        "n_components": _processing["mnf"]["n_components"],
        "n_endmembers": N_ENDMEMBERS,
        "vca_snr_input": _processing["vca"]["snr_input"],
    }

    run_steps(ctx, STEPS)

    write_endmember_spectra(ref_save_path, ctx["wavelengths"], ctx["E"].as_features_samples().data)
    print(f"Saved {N_ENDMEMBERS} endmember spectra to {ref_save_path}")
    print(f"Inspect {save_path}endmembers_spectrum.png and the sad/l2 distance reports "
          f"to pick out which endmember index is CaOH.")
