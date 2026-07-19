from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def _load(name: str) -> dict:
    with open(CONFIG_DIR / name) as f:
        return yaml.safe_load(f)


def load_paths() -> dict:
    return _load("paths.yaml")


def load_spectral_ranges() -> dict:
    return _load("spectral_ranges.yaml")


def load_processing() -> dict:
    return _load("processing.yaml")
