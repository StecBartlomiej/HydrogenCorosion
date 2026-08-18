from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from src import config
from src.io import envi
from src.io.reference_csv import RefType
from src.preprocessing.calibration import calibrate

_paths = config.load_paths()
_spectral = config.load_spectral_ranges()

BANDS_START = _spectral["band_start"]
BANDS_END = _spectral["band_end"]

REF_SPECTRA_PATH = Path(_paths["ref_spectra_root"])
REF_DARK = Path(_paths["ref_spectra_dark_ref"])
REF_WHITE = _paths["ref_spectra_white_ref"]


def load_ref_black():
    cube = envi.load_hcube(str(REF_SPECTRA_PATH / REF_DARK))
    dark = np.mean(cube[:, :, BANDS_START:BANDS_END], axis=0)
    return dark


def load_ref_white():
    path = REF_SPECTRA_PATH / REF_WHITE / "capture" / f"{REF_WHITE}.hdr"
    cube = envi.load_hcube(str(path))
    white = np.mean(cube[:, :, BANDS_START:BANDS_END], axis=0)
    return white


class RefSpectraLoader:
    """Loads raw ENVI captures + ROI labels from ref_spectra_root (the pure
    mineral reference library), as opposed to the precomputed mean-spectra
    CSV read by src/io/reference_csv.py. Structurally mirrors
    src/io/dataset.py's DataLoader (same calibrate + ROI-crop pipeline).

    Directory-name spelling ("krystobalit", "trydimit") doesn't match the
    RefType enum values ("crystobalit", "trydymit") - SAMPLE_PREFIXES maps
    between them by prefix, not equality, since e.g. both "quartz_..." and
    "quartz2_..." must map to RefType.Quartz.
    """

    SAMPLE_PREFIXES = {
        "quartz": RefType.Quartz,
        "krystobalit": RefType.Crystobalit,
        "trydimit": RefType.Trydymit,
    }
    EXCLUDED_PREFIXES = ("dark", "white")

    def __init__(self, dataset_path=REF_SPECTRA_PATH):
        self.dataset_path = Path(dataset_path)

        self.dark = load_ref_black()
        self.white = load_ref_white()

        self._samples = self._discover_samples()

    def _discover_samples(self) -> dict[str, RefType]:
        samples = {}
        for entry in sorted(self.dataset_path.iterdir()):
            if not entry.is_dir() or entry.name.startswith(self.EXCLUDED_PREFIXES):
                continue
            for prefix, ref_type in self.SAMPLE_PREFIXES.items():
                if entry.name.startswith(prefix):
                    samples[entry.name] = ref_type
                    break
        return samples

    def sample_path(self, name: str) -> Path:
        return self.dataset_path / name / "capture" / f"{name}.hdr"

    def roi_path(self, name: str) -> Path:
        return self.dataset_path / name / "roi.json"

    def get_wavelengths(self, name: str):
        wavelengths = envi.load_wavelengths(self.sample_path(name))
        wavelengths = wavelengths[BANDS_START:BANDS_END]
        return wavelengths

    def load_cube(self, name: str) -> np.ndarray:
        cube = envi.load_hcube(str(self.sample_path(name)))
        cube = cube[:, :, BANDS_START:BANDS_END]

        cube = calibrate(cube, self.dark, self.white)

        roi = envi.load_roi(self.roi_path(name))
        cube = envi.roi_from_hcube(cube, roi)
        return cube  # [Height, Width, Band]

    def iter_samples(self) -> Iterator[tuple[str, RefType]]:
        for name, ref_type in self._samples.items():
            yield name, ref_type

    def pixels_by_type(self) -> dict[RefType, np.ndarray]:
        """All ROI pixels, flattened and pooled per mineral type across its
        1-2 captures (needed for a meaningful per-band variance estimate -
        there are only 2 captures per mineral, too few at the sample-mean
        level)."""
        chunks: dict[RefType, list[np.ndarray]] = {}
        for name, ref_type in self.iter_samples():
            cube = self.load_cube(name)
            flat = cube.reshape(-1, cube.shape[2])
            chunks.setdefault(ref_type, []).append(flat)
        return {ref_type: np.concatenate(parts, axis=0) for ref_type, parts in chunks.items()}


if __name__ == "__main__":
    loader = RefSpectraLoader()

    for name, ref_type in loader.iter_samples():
        cube = loader.load_cube(name)
        print(name, ref_type, cube.shape)

    for ref_type, pixels in loader.pixels_by_type().items():
        print(ref_type, pixels.shape)
