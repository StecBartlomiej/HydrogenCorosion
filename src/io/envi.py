import json

import spectral.io.envi as envi


def load_hcube(file):
    img = envi.open(file).load()  # type: ignore
    return img


def load_wavelengths(file):
    file = envi.read_envi_header(file)
    wavelgnths = [float(x) for x in file['wavelength']]
    return wavelgnths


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
