from __future__ import annotations

import numpy as np
from pysptools.abundance_maps import FCLS

from src.io.results import write_mean_abundance, write_text
from src.detection.spectral_angle import sad_report, l2_report
from src.preprocessing.reduction import reduce_mnf, reduce_pca
from src.preprocessing.derivatives import savgol_smooth_cube
from src.unmixing.extractors import vca_extract, nfindr_extract, endmembers_from_indices
from src.viz.spectral_plots import plot_false_color, plot_spectra, plot_2d_projection


def step_false_color(ctx):
    plot_false_color(ctx["cube"], ctx["save_path"])


def step_reduce_mnf(ctx):
    reduced, mnf_transform = reduce_mnf(ctx["cube"], ctx["n_components"])
    ctx["search_cube"] = reduced
    ctx["reduction_info"] = mnf_transform


def step_plot_mnf_components(ctx):
    ctx["reduction_info"].plot_components(ctx["save_path"], ctx["n_components"], "viridis")


def step_extract_vca(ctx):
    idx, info = vca_extract(ctx["search_cube"], ctx["n_endmembers"], snr_input=ctx["vca_snr_input"])
    ctx["idx"] = idx
    ctx["extraction_info"] = info


def step_plot_search_space_2d(ctx):
    h, w, k = ctx["search_cube"].shape
    search_flat = ctx["search_cube"].reshape(h * w, k)
    plot_2d_projection(
        search_flat[:, :2], search_flat[ctx["idx"], :2],
        ctx["save_path"], "MNF 2D.png", title="MNF 2D",
    )


def step_plot_pca_2d(ctx):
    # fixed 2D visualization, always plain PCA(2), independent of whichever
    # reducer was used elsewhere in this pipeline for extraction
    pca2d_cube, pca2d = reduce_pca(ctx["cube"], 2)
    pixels_2d = pca2d_cube.reshape(-1, 2)
    e2d = pca2d.transform(ctx["E"].T)
    plot_2d_projection(pixels_2d, e2d, ctx["save_path"], "PCA 2D.png", title="PCA 2D")

    ref_points = {
        ref_sample.name: pca2d.transform(ref_sample.y.reshape(1, -1))[0]
        for ref_sample in ctx["img_ref_dataset"].iter_samples()
    }
    plot_2d_projection(pixels_2d, e2d, ctx["save_path"],
                        "ref_endmembers_to_reference_spectrum.png", title="PCA 2D",
                        ref_points=ref_points)


def step_savgol_smooth(ctx):
    sg = ctx["savgol"]
    ctx["cube"] = savgol_smooth_cube(
        ctx["cube"], window_length=sg["window_length"], polyorder=sg["polyorder"], deriv=sg["deriv"],
    )


def step_extract_nfindr(ctx):
    # ctx.get("search_cube") is None unless a reduce_* step ran earlier -
    # pysptools then falls back to its own internal PCA transform.
    idx, info = nfindr_extract(
        ctx["cube"], ctx["n_endmembers"], search_cube=ctx.get("search_cube"), maxit=ctx.get("nfindr_maxit"),
    )
    ctx["idx"] = idx
    ctx["extraction_info"] = info


def step_plot_nfindr(ctx):
    ctx["extraction_info"]["nfindr"].plot(ctx["save_path"], None, "endmembers")


def step_endmembers(ctx):
    ctx["E"] = endmembers_from_indices(ctx["cube"], ctx["idx"])


def step_plot_spectra(ctx):
    E, wl, save_path = ctx["E"], ctx["wavelengths"], ctx["save_path"]
    ref, xlim = ctx["img_ref_dataset"], ctx["xlim"]
    plot_spectra(wl, E, ref, xlim, save_path, "endmembers_to_img_reference_spectrum.png")
    plot_spectra(wl, E, ref, xlim, save_path, "img_reference_spectrum.png", show_refs=False)
    plot_spectra(wl, E, ref, xlim, save_path, "endmembers_spectrum.png", show_endmembers=False)


def step_write_distance_reports(ctx):
    write_text(ctx["save_path"] + "sad_distance_img_ref.txt", sad_report(ctx["E"], ctx["img_ref_dataset"]))
    write_text(ctx["save_path"] + "l2_distance_img_ref.txt", l2_report(ctx["E"], ctx["img_ref_dataset"]))


def step_fcls(ctx):
    fcls = FCLS()
    abundance_maps = fcls.map(ctx["cube"], ctx["E"].T)
    ctx["fcls"] = fcls
    ctx["abundance_maps"] = abundance_maps
    ctx["mean_abundance"] = np.mean(abundance_maps, axis=(0, 1))


def step_plot_fcls(ctx):
    ctx["fcls"].plot(ctx["save_path"], None, "none", "viridis", None, "endmembers_spectra")


def step_write_mean_abundance(ctx):
    write_mean_abundance(ctx["save_path"] + "mean_abundance_result.txt", ctx["mean_abundance"])
