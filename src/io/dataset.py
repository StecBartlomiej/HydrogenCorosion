from __future__ import annotations

from enum import IntEnum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.io import envi
from src.preprocessing.calibration import calibrate

_paths = config.load_paths()
_spectral = config.load_spectral_ranges()

BANDS_START = _spectral["band_start"]
BANDS_END = _spectral["band_end"]
BANDS = BANDS_END - BANDS_START

DATASET_PATH = Path(_paths["dataset_root"])

DATA_N = _paths["samples"]["N"]
DATA_P = _paths["samples"]["P"]
DATA_W = _paths["samples"]["W"]

DARK_REF = Path(_paths["dark_ref"])
WHITE_REF = _paths["white_ref"]
SMALL_WHITE_REF = _paths["small_white_ref"]

WHITE_ROW_CROP = tuple(_paths["white_row_crop"])
SMALL_WHITE_ROW_CROP = tuple(_paths["small_white_row_crop"])


def load_black():
    cube = envi.load_hcube(DATASET_PATH / DARK_REF)
    dark = np.mean(cube[:, :, BANDS_START:BANDS_END], axis=0)
    return dark


def load_white():
    path = DATASET_PATH / WHITE_REF / "capture" / f"{WHITE_REF}.hdr"
    cube = envi.load_hcube(path)
    lo, hi = WHITE_ROW_CROP
    cube = cube[lo:hi, :, BANDS_START:BANDS_END]
    white = np.mean(cube, axis=0)
    return white


def load_white_small():
    path = DATASET_PATH / SMALL_WHITE_REF / "capture" / f"{SMALL_WHITE_REF}.hdr"
    cube = envi.load_hcube(path)
    lo, hi = SMALL_WHITE_ROW_CROP
    cube = cube[lo:hi, :, BANDS_START:BANDS_END]
    white = np.mean(cube, axis=0)
    return white


class Label(IntEnum):
    N = 0
    P = 1
    W = 2


class DataLoader:
    def __init__(self, dataset_path=DATASET_PATH):
        self.dataset_path = Path(dataset_path)

        self.dark = load_black()
        self.white = load_white()
        self.white_small = load_white_small()

        self.samples = {
            Label.N: DATA_N,
            Label.P: DATA_P,
            Label.W: DATA_W,
        }

        self._label_lookup = {
            name: label
            for label, names in self.samples.items()
            for name in names
        }

    def sample_path(self, name: str) -> Path:
        return (
            self.dataset_path
            / name
            / "capture"
            / f"{name}.hdr"
        )

    def roi_path(self, name: str) -> Path:
        return self.dataset_path / name / 'roi.json'

    def get_wavelengths(self, name: str):
        wavelengths = envi.load_wavelengths(self.sample_path(name))
        wavelengths = wavelengths[BANDS_START:BANDS_END]
        return wavelengths

    def load_cube(self, name: str) -> np.ndarray:
        cube = envi.load_hcube(str(self.sample_path(name)))
        cube = cube[:, :, BANDS_START:BANDS_END]

        curr_white = self.white_small if self.is_small(name) else self.white

        cube = calibrate(cube, self.dark, curr_white)

        roi = envi.load_roi(self.roi_path(name))
        cube = envi.roi_from_hcube(cube, roi)
        return cube # [Heigth, Width, Band]

    def load_full_cube(self, name: str):
        cube = envi.load_hcube(str(self.sample_path(name)))
        cube = cube[:, :, BANDS_START:BANDS_END]

        curr_white = self.white_small if self.is_small(name) else self.white

        cube = calibrate(cube, self.dark, curr_white)
        return cube # [Heigth, Width, Band]

    def get_rgb_img(self, name):
        path = DATASET_PATH / name / f"{name}.png"
        img = plt.imread(path)
        return img

    def get_label(self, name: str) -> Label:
        return self._label_lookup[name]

    def get_samples(self, label=None):
        if label is None:
            return list(self._label_lookup.keys())

        return self.samples[label]

    def iter_samples(self):
        for name, label in self._label_lookup.items():
            yield name, label

    def is_small(self, name: str) -> bool:
        return name.startswith("small_")


if __name__ == "__main__":
    loader = DataLoader()

    for name, label in loader.iter_samples():
        hcube = loader.load_cube(name)
        print(loader.get_wavelengths(name))
        print(hcube.shape)

        from src.viz.false_color import false_color
        img = false_color(hcube)
        plt.imshow(img)
        plt.show()
