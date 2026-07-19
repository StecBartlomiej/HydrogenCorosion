import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

from src import config
from src.io import dataset as ds
from src.io.reference_csv import DataLoader as ImgRefDataset
from src.pipeline import run_steps
import src.steps as steps

# Alternate baseline: no dimensionality reduction, NFINDR endmember
# extraction directly on Savitzky-Golay-smoothed spectra, run on all
# samples. Same src/steps.py building blocks as 00_vca_mnf_baseline.py,
# just a different STEPS list.
#
# NOTE: currently broken independent of this refactor - pysptools' NFINDR
# calls scipy.linalg._flinalg, which was removed in the installed scipy
# (1.17.1). Left in place structurally; not a regression from this refactor.

STEPS = [
    steps.step_false_color,
    steps.step_savgol_smooth,
    steps.step_extract_nfindr,
    steps.step_endmembers,
    steps.step_plot_nfindr,
    steps.step_plot_spectra,
    steps.step_write_distance_reports,
    steps.step_fcls,
    steps.step_plot_fcls,
    steps.step_write_mean_abundance,
]


if __name__ == '__main__':
    img_ref_dataset = ImgRefDataset()

    _paths = config.load_paths()
    _processing = config.load_processing()
    _spectral = config.load_spectral_ranges()

    main_folder = os.path.join(_paths["outputs_root"], "figures", "00b_nfindr_baseline") + "/"
    os.makedirs(main_folder, exist_ok=True)

    data_loader = ds.DataLoader()

    for name, label in data_loader.iter_samples():
        save_path = main_folder + name + "/"
        os.makedirs(save_path, exist_ok=True)
        print(name)

        ctx = {
            "name": name,
            "label": label,
            "cube": data_loader.load_cube(name),
            "wavelengths": data_loader.get_wavelengths(name),
            "save_path": save_path,
            "img_ref_dataset": img_ref_dataset,
            "xlim": _spectral["wavelength_display_range"],
            "n_endmembers": _processing["n_endmembers"]["by_label"].get(
                label.name, _processing["n_endmembers"]["default"]
            ),
            "nfindr_maxit": _processing["nfindr"]["maxit"],
            "savgol": _processing["savgol"],
        }

        run_steps(ctx, STEPS)
