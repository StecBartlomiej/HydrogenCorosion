from __future__ import annotations

import numpy as np
from pysptools.abundance_maps import FCLS
from sklearn.decomposition import PCA

from src.common.hcube import HCube, Layout
from src.io.results import write_mean_abundance, write_text
from src.detection.spectral_angle import sad_report, l2_report
from src.preprocessing.reduction import reduce_mnf, reduce_pca
from src.preprocessing.derivatives import savgol_smooth_cube
from src.preprocessing.transforms import continuum_removal
from src.unmixing.extractors import vca_extract, nfindr_extract, endmembers_from_indices
from src.viz.spectral_plots import plot_false_color, plot_spectra, plot_2d_projection, plot_2d_clusters

from sklearn.cluster import KMeans, DBSCAN, HDBSCAN



def step_false_color(ctx):
    plot_false_color(ctx["cube"].as_hwb().data, ctx["save_path"])


def step_continuum_removal(ctx):
    h, w, _ = ctx["cube"].as_hwb().data.shape
    flat = ctx["cube"].as_samples_features().data
    removed, wl = continuum_removal(ctx["wavelengths"], flat, wl_window=ctx.get("continuum_wl_window"))
    ctx["cube"] = HCube.from_hwb(removed.reshape(h, w, -1))
    ctx["wavelengths"] = wl


def step_reduce_mnf(ctx):
    reduced, mnf_transform = reduce_mnf(ctx["cube"].as_hwb().data, ctx["n_components"])
    ctx["search_cube"] = HCube.from_hwb(reduced)
    ctx["reduction_info"] = mnf_transform


def step_plot_mnf_components(ctx):
    ctx["reduction_info"].plot_components(ctx["save_path"], ctx["n_components"], "viridis")


def step_extract_vca(ctx):
    idx, info = vca_extract(ctx["search_cube"].as_hwb().data, ctx["n_endmembers"], snr_input=ctx["vca_snr_input"])
    ctx["idx"] = idx
    ctx["extraction_info"] = info


def step_plot_search_space_2d(ctx):
    search_flat = ctx["search_cube"].as_samples_features().data
    plot_2d_projection(
        search_flat[:, :2], search_flat[ctx["idx"], :2],
        ctx["save_path"], "MNF 2D.png", title="MNF 2D",
    )


def step_plot_pca_2d(ctx):
    # fixed 2D visualization, always plain PCA(2), independent of whichever
    # reducer was used elsewhere in this pipeline for extraction
    pca2d_cube, pca2d = reduce_pca(ctx["cube"].as_hwb().data, 2)
    pixels_2d = HCube.from_hwb(pca2d_cube).as_samples_features().data
    e2d = pca2d.transform(ctx["E"].as_samples_features().data)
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
    ctx["cube"] = HCube.from_hwb(savgol_smooth_cube(
        ctx["cube"].as_hwb().data, window_length=sg["window_length"], polyorder=sg["polyorder"], deriv=sg["deriv"],
    ))


def step_extract_nfindr(ctx):
    # ctx.get("search_cube") is None unless a reduce_* step ran earlier -
    # pysptools then falls back to its own internal PCA transform.
    search_cube = ctx.get("search_cube")
    idx, info = nfindr_extract(
        ctx["cube"].as_hwb().data, ctx["n_endmembers"],
        search_cube=(search_cube.as_hwb().data if search_cube is not None else None),
        maxit=ctx.get("nfindr_maxit"),
    )
    ctx["idx"] = idx
    ctx["extraction_info"] = info


def step_plot_nfindr(ctx):
    ctx["extraction_info"]["nfindr"].plot(ctx["save_path"], None, "endmembers")


def step_endmembers(ctx):
    E = endmembers_from_indices(ctx["cube"].as_hwb().data, ctx["idx"])
    ctx["E"] = HCube(E, Layout.FEATURES_SAMPLES)


def step_plot_spectra(ctx):
    E, wl, save_path = ctx["E"].as_features_samples().data, ctx["wavelengths"], ctx["save_path"]
    ref, xlim = ctx["img_ref_dataset"], ctx["xlim"]
    plot_spectra(wl, E, ref, xlim, save_path, "endmembers_to_img_reference_spectrum.png")
    plot_spectra(wl, E, ref, xlim, save_path, "img_reference_spectrum.png", show_refs=False)
    plot_spectra(wl, E, ref, xlim, save_path, "endmembers_spectrum.png", show_endmembers=False)


def step_plot_endmembers(ctx):
    """Like step_plot_spectra but skips the img_ref_dataset overlay - use
    this instead when the cube (and E) has gone through a transform, e.g.
    continuum removal, that img_ref_dataset's raw reflectance spectra
    haven't, making a direct comparison meaningless."""
    E, wl, save_path = ctx["E"].as_features_samples().data, ctx["wavelengths"], ctx["save_path"]
    plot_spectra(wl, E, None, ctx["xlim"], save_path, "endmembers_spectrum.png", show_refs=False)


def step_write_distance_reports(ctx):
    E = ctx["E"].as_features_samples().data
    write_text(ctx["save_path"] + "sad_distance_img_ref.txt", sad_report(E, ctx["img_ref_dataset"]))
    write_text(ctx["save_path"] + "l2_distance_img_ref.txt", l2_report(E, ctx["img_ref_dataset"]))


def step_fcls(ctx):
    fcls = FCLS()
    abundance_maps = fcls.map(ctx["cube"].as_hwb().data, ctx["E"].as_samples_features().data)
    ctx["fcls"] = fcls
    ctx["abundance_maps"] = abundance_maps
    ctx["mean_abundance"] = np.mean(abundance_maps, axis=(0, 1))


def step_plot_fcls(ctx):
    ctx["fcls"].plot(ctx["save_path"], None, "none", "viridis", None, "endmembers_spectra")


def step_write_mean_abundance(ctx):
    write_mean_abundance(ctx["save_path"] + "mean_abundance_result.txt", ctx["mean_abundance"])

def step_plot_clusters(ctx):
    result_key = 'cluster_result'
    labels = ctx[result_key]['labels']
    centers = ctx[result_key]['centers']
    X = ctx[result_key]['input'].as_samples_features().data

    if X.shape[1] > 2:
        pca2d = PCA(n_components=2).fit(X)
        X = pca2d.transform(X)
        centers = pca2d.transform(centers)

    plot_2d_clusters(
        pixels_2d=X,
        centers=centers,
        labels=labels,
        save_path=ctx['save_path'],
        filename=f'2d_proejction_cluster_{ctx[result_key]['algorithm']}'
    )

def step_run_kmeans(ctx, input_key: str):
    X_hcube = ctx[input_key].as_samples_features()

    kmeans = KMeans(**ctx['kmeans_params']).fit(X_hcube.data)

    ctx['cluster_result'] = {
        'input': X_hcube,
        'labels': kmeans.labels_,
        'centers': kmeans.cluster_centers_,
        'algorithm': 'kmeans'
    }

def step_run_hdbscan(ctx, input_key: str):
    X_hcube = ctx[input_key].as_samples_features()

    hdbscan = HDBSCAN(**ctx['hdbscan_params']).fit(X_hcube.data)
    labels = hdbscan.labels_

    unique_labels = np.sort(np.unique(labels[labels != -1]))
    centers = np.array([X_hcube.data[labels == label].mean(axis=0) for label in unique_labels])

    ctx['cluster_result'] = {
        'input': X_hcube,
        'labels': labels,
        'centers': centers,
        'algorithm': 'hdbscan'
    }

