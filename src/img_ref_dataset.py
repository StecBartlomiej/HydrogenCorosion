from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterator
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from enum import IntEnum, StrEnum

from scipy.signal import savgol_filter

import hsi
import os
import pandas as pd

BANDS_START = 2
BANDS_END = 213 +  1
BANDS = BANDS_END - BANDS_START


DATASET_PATH = Path("/home/bartek/python/ref_spectra/")

CSV_FILE = "img_ref_spectra.csv"

class RefType(StrEnum):
    Quartz = "quartz"
    Crystobalit = 'crystobalit'
    Trydymit = 'trydymit'


@dataclass
class RefSample:
    name: str
    x: np.ndarray
    y: np.ndarray

    def savgol(self, window_length, polyorder, deriv):
        return replace(
                self, 
                y=savgol_filter(self.y, 
                                window_length=window_length,
                                polyorder=polyorder,
                                deriv=deriv
                                )
                )


class DataLoader:
    def __init__(self, transform=None, dataset_path=DATASET_PATH):
        self.dataset_path = Path(dataset_path)

        self.df = pd.read_csv(dataset_path / CSV_FILE, header=None)

        self.idx_table = {
                RefType.Trydymit: 1,
                RefType.Crystobalit: 2,
                RefType.Quartz: 3,
                }
        self.wavelengths = self.df.iloc[:, 0].to_numpy()
        self.transform = transform

    def get_wavelengths(self):
        return self.wavelengths

    def get_ref(self, type: RefType) -> RefSample:
        idx = self.idx_table[type]
        data = self.df.iloc[:, idx].to_numpy()

        if self.transform:
            data = self.transform(data)

        sample = RefSample(
                name=type.value, 
                x=self.wavelengths,
                y=data,
                )

        return sample

    def iter_samples(self) -> Iterator[RefSample]:
        for name in self.idx_table.keys(): 
            yield self.get_ref(name)


if __name__ == '__main__':
    loader = DataLoader()
    print(loader.get_ref(RefType.Crystobalit))
