import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math
import os
import shutil

import matplotlib.pyplot as plt

from src import config
from src.io import dataset as ds
from src.pipeline import run_steps
from src.viz.false_color import false_color_shared
from src.viz.spectral_plots import plot_false_color, plot_rgb

# False-color visualization gallery: per sample, copy the raw capture PNG and
# render false color for both the full uncropped hcube and the ROI-cropped
# hcube (independent PCA per image, via the existing false_color()/
# plot_false_color()). Additionally renders every sample's ROI hcube through
# one PCA fit pooled across the whole dataset, so those renders share a
# single color mapping and are directly comparable sample-to-sample.
# Local step functions only - not added to the shared src/steps.py.


def step_copy_png(ctx):
    src_png = ctx["png_path"]
    if not src_png.exists():
        print(f"  {ctx['name']}: no PNG at {src_png}, skipping copy")
        return
    shutil.copy2(src_png, ctx["save_path"] + src_png.name)


def step_plot_false_color_full(ctx):
    plot_false_color(ctx["full_cube"], ctx["save_path"], "false_color_full.png")


def step_plot_false_color_roi(ctx):
    plot_false_color(ctx["roi_cube"], ctx["save_path"], "false_color_roi.png")


STEPS = [
    step_copy_png,
    step_plot_false_color_full,
    step_plot_false_color_roi,
]


if __name__ == '__main__':
    _paths = config.load_paths()

    main_folder = os.path.join(_paths["outputs_root"], "figures", "00_false_color_gallery_ignore_up") + "/"
    os.makedirs(main_folder, exist_ok=True)

    dataset_root = Path(_paths["dataset_root"])
    data_loader = ds.DataLoader()

    names = []
    roi_cubes = []

    for name, label in data_loader.iter_samples():
        print(name)

        if name != "small_N1_down_2026-04-10_16-11-28":
            if 'up' in name: 
                print(f"Detected 'up' in {name}, IGNOREING THE SAMPLE")
                continue

        #     if 'small' in name:
        #         print(f"Detected 'small' in name {name}, IGNOREING THE SAMPLE")
        #         continue

        save_path = main_folder + name + "/"
        os.makedirs(save_path, exist_ok=True)

        full_cube = data_loader.load_full_cube(name)
        roi_cube = data_loader.load_cube(name)

        ctx = {
            "name": name,
            "label": label,
            "full_cube": full_cube,
            "roi_cube": roi_cube,
            "save_path": save_path,
            "png_path": dataset_root / name / f"{name}.png",
        }

        run_steps(ctx, STEPS)

        names.append(name)
        roi_cubes.append(roi_cube)

    if roi_cubes:
        global_folder = main_folder + "global_pca/"
        os.makedirs(global_folder, exist_ok=True)

        rgbs = false_color_shared(roi_cubes)
        for name, rgb in zip(names, rgbs):
            plot_rgb(rgb, global_folder, f"{name}.png", title=name)

        n_cols = 5
        n_rows = math.ceil(len(names) / n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
        axes = axes.flatten() if len(names) > 1 else [axes]

        for ax, name, rgb in zip(axes, names, rgbs):
            ax.imshow(rgb)
            ax.set_title(name, fontsize=8)
            ax.axis('off')
        for ax in axes[len(names):]:
            ax.axis('off')

        fig.tight_layout()
        fig.savefig(main_folder + "global_pca_grid.png", bbox_inches='tight', dpi=500)
        plt.close(fig)

        print(f"\nSaved shared-PCA gallery ({len(names)} samples) to {global_folder} and {main_folder}global_pca_grid.png")
