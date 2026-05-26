from __future__ import annotations

from logging import lastResort
import os
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from typing import Iterable, Iterator
import numpy as np
from pysptools.noise import Whiten
import matplotlib.pyplot as plt

import hsi
import os

BANDS_START = 2
BANDS_END = 213 +  1
BANDS = BANDS_END - BANDS_START


DATASET_PATH = Path("/home/bartek/python/hydrogen_dataset/")

DATA_N = [
    "N2_down_2026-04-10_15-46-26",
    "N2_up_2026-04-10_15-47-41",

    "small_N1_down_2026-04-10_16-11-28",
    "small_N1_up_2026-04-10_16-12-39",
    "small_N3_down_2026-04-10_16-28-11",
    "small_N3_up_2026-04-10_16-27-06",
]

DATA_P = [
    "small_P4_down_2026-04-10_16-16-07",
    "small_P4_up_2026-04-10_16-14-39",
    "small_P5_down_2026-04-10_16-30-51",
    "small_P5_up_2026-04-10_16-29-29",
        ]

DATA_W = [
    "small_WA1_down_2026-04-10_16-37-22",
    "small_WA1_half_2026-04-10_16-38-35",
    "small_WA1_up_2026-04-10_16-36-02",
    "small_WB1_down_2026-04-10_16-23-40",
    "small_WB1_up_2026-04-10_16-24-58",
    "small_WC1_down_2026-04-10_16-08-50",
    "small_WC1_up_2026-04-10_16-07-35",
    "small_WD1_down_2026-04-10_16-33-38",
    "small_WD1_up_2026-04-10_16-32-18",

    "WA1_down_2026-04-10_15-43-26",
    "WA1_up_2026-04-10_15-42-14",
    "WB1_down_2026-04-10_15-50-45",
    "WB1_up_2026-04-10_15-49-31",
        ]

DARK_REF = Path(
        "black_2026-04-10_15-32-09",
        "capture",
        "DARKREF_black_2026-04-10_15-32-09.hdr"
                        )

WHITE_REF = "white_2026-04-10_15-34-48"

SMALL_WHITE_REF = "white_2_2026-04-10_15-55-54"


def load_black():
    cube = hsi.load_hcube(DATASET_PATH / DARK_REF)
    dark = np.mean(cube[:, :, BANDS_START:BANDS_END], axis=0)
    return dark

def load_white():
    path = DATASET_PATH / WHITE_REF / "capture" / f"{WHITE_REF}.hdr"
    cube = hsi.load_hcube(path) 
    cube = cube[300:400, :, BANDS_START:BANDS_END]
    white = np.mean(cube, axis=0)
    return white


def load_white_small():
    path = DATASET_PATH / SMALL_WHITE_REF / "capture" / f"{SMALL_WHITE_REF}.hdr"
    cube = hsi.load_hcube(path) 
    cube = cube[340:440, :, BANDS_START:BANDS_END]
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
        wavelengths = hsi.load_wavelengths(self.sample_path(name))
        wavelengths = wavelengths[BANDS_START:BANDS_END]
        return wavelengths


    def load_cube(self, name: str) -> np.ndarray:
        cube = hsi.load_hcube(str(self.sample_path(name)))
        cube = cube[:, :, BANDS_START:BANDS_END]

        curr_white = self.white_small if  self.is_small(name) else self.white

        cube = hsi.calibrate(cube, self.dark, curr_white)

        roi = hsi.load_roi(self.roi_path(name))
        cube = hsi.roi_from_hcube(cube, roi)
        return cube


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

        img = hsi.false_color(hcube)
        plt.imshow(img)
        plt.show()

    



