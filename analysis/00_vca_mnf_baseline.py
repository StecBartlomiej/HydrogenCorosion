import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

from src import config
from src.common.hcube import HCube
from src.io import dataset as ds
from src.io.reference_csv import DataLoader as ImgRefDataset
from src.pipeline import run_steps
import src.steps as steps

# Baseline: MNF-reduced search space, VCA extraction, W samples only.
# To try a different combo: import a different step from src/steps.py and
# swap it into STEPS below (e.g. swap step_reduce_mnf for a PCA-reducer
# step), reorder, or add a brand new one - no config object to edit, no
# step function bodies live in this file.

STEPS = [
    steps.step_false_color,
    #steps.step_continuum_removal,
    steps.step_reduce_mnf,
    #steps.step_plot_mnf_components,
    steps.step_extract_vca,
    #steps.step_plot_search_space_2d,
    steps.step_endmembers,
    steps.step_plot_endmembers,
    steps.step_fcls,
    steps.step_plot_fcls,
    steps.step_write_mean_abundance,
    #steps.step_plot_pca_2d,
]


if __name__ == '__main__':
    img_ref_dataset = ImgRefDataset()

    _paths = config.load_paths()
    _processing = config.load_processing()
    _spectral = config.load_spectral_ranges()

    main_folder = os.path.join(_paths["outputs_root"], "figures", "00_vca_mnf_baseline_multiple") + "/"
    os.makedirs(main_folder, exist_ok=True)

    data_loader = ds.DataLoader()

    for name, label in data_loader.iter_samples():
        if label != ds.Label.W:
            continue

        n_endmembers = [3, 4, 5, 6, 7, 8]

        for n_end in n_endmembers:
            save_path = main_folder + name + "/" + f"{n_end}/"
            os.makedirs(save_path, exist_ok=True)
            print(name)

            ctx = {
                "name": name,
                "label": label,
                "cube": HCube.from_hwb(data_loader.load_cube(name)),
                "wavelengths": data_loader.get_wavelengths(name),
                "save_path": save_path,
                "img_ref_dataset": img_ref_dataset,
                "xlim": _spectral["wavelength_display_range"],
                "n_components": 15,
                "n_endmembers":  n_end,
                "vca_snr_input": _processing["vca"]["snr_input"],
            }

            run_steps(ctx, STEPS)
