import numpy as np
from sklearn.decomposition import PCA


def false_color(cube):

    def normalize(x):
        low, high = np.percentile(x, (2, 98))

        x = np.clip(x, low, high)
        x = (x - low) / (high - low + 1e-8)

        return x

    h, w, b = cube.shape
    X = cube.reshape(-1, b)

    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X)

    rgb = X_pca.reshape(h, w, 3)

    for i in range(3):
        rgb[:, :, i] = normalize(rgb[:, :, i])
    return rgb


def false_color_shared(cubes: list[np.ndarray]) -> list[np.ndarray]:
    """False color for a list of cubes using one PCA(3) fit on pixels pooled
    across all of them, and one set of per-channel percentiles (also pooled)
    for normalization - so the resulting RGBs share a single color mapping
    and are directly comparable across cubes, unlike `false_color()` which
    fits/normalizes independently per call."""
    flat = [cube.reshape(-1, cube.shape[2]) for cube in cubes]

    pca = PCA(n_components=3)
    pca.fit(np.concatenate(flat, axis=0))

    transformed = [pca.transform(x) for x in flat]
    pooled = np.concatenate(transformed, axis=0)
    low, high = np.percentile(pooled, (2, 98), axis=0)

    rgbs = []
    for cube, x_pca in zip(cubes, transformed):
        h, w, _ = cube.shape
        rgb = np.clip(x_pca, low, high)
        rgb = (rgb - low) / (high - low + 1e-8)
        rgbs.append(rgb.reshape(h, w, 3))
    return rgbs
