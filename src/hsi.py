import numpy as np
import spectral.io.envi as envi
from sklearn.decomposition import PCA
import json


def load_hcube(file):
    img = envi.open(file).load() # type: ignore
    return img

def load_wavelengths(file):
    file = envi.read_envi_header(file)
    wavelgnths = [float(x) for x in file['wavelength']]
    return wavelgnths


def calibrate(raw, dark, white):
    hcube = (raw - dark) / (white - dark)
    return hcube

def load_roi(path):
    with open(path, "r") as f:
        data = json.load(f) 
    return data['rois'][0]


def roi_from_hcube(hcube, roi):
    x = roi['x']
    y = roi['y']
    w = roi['w']
    h = roi['h']
    return hcube[y:(y+h), x:(x+w), :]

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

