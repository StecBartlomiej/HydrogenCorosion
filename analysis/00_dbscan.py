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


step_run_hdbscan = lambda ctx: steps.step_run_hdbscan(ctx, "search_cube")

STEPS = [
    steps.step_false_color,
    steps.step_reduce_mnf,
    steps.step_plot_mnf_components,
    step_run_hdbscan,
    steps.step_plot_clusters,
    #steps.step_plot_search_space_2d,
    #steps.step_endmembers,
    #steps.step_plot_spectra,
    #steps.step_write_distance_reports,
    #steps.step_fcls,
    #steps.step_plot_fcls,
    #steps.step_write_mean_abundance,
    #steps.step_plot_pca_2d,
]


if __name__ == '__main__':
    img_ref_dataset = ImgRefDataset()

    _paths = config.load_paths()
    _processing = config.load_processing()
    _spectral = config.load_spectral_ranges()

    main_folder = os.path.join(_paths["outputs_root"], "figures", "00_dbscan") + "/"
    os.makedirs(main_folder, exist_ok=True)

    data_loader = ds.DataLoader()

    for name, label in data_loader.iter_samples():
        save_path = main_folder + name + "/"
        os.makedirs(save_path, exist_ok=True)
        print(name)

        cube = HCube.from_hwb(data_loader.load_cube(name))

        ctx = {
            "name": name,
            "label": label,
            "cube": cube,
            "wavelengths": data_loader.get_wavelengths(name),
            "save_path": save_path,
            "img_ref_dataset": img_ref_dataset,
            "xlim": [900, 1700],
            "n_components": 10,
            "hdbscan_params": {
                'copy': True,
                'min_cluster_size': 50
            }
        }

        run_steps(ctx, STEPS)
