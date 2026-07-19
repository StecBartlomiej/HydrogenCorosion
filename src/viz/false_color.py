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
