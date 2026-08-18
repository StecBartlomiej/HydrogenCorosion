import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

EXCLUDED_PREFIXES = ("dark", "white")


def find_sample_dirs(ref_spectra_root: Path):
    for path in sorted(ref_spectra_root.iterdir()):
        if not path.is_dir():
            continue
        if path.name.lower().startswith(EXCLUDED_PREFIXES):
            continue
        yield path


def label_sample(sample_dir: Path):
    png_path = sample_dir / f"{sample_dir.name}.png"
    if not png_path.exists():
        print(f"Skipping {sample_dir.name}: no PNG found at {png_path}")
        return

    img = cv2.imread(str(png_path))
    x, y, w, h = cv2.selectROI(sample_dir.name, img, showCrosshair=True)
    cv2.destroyAllWindows()

    if w == 0 or h == 0:
        print(f"Skipping {sample_dir.name}: empty selection")
        return

    roi = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
    data = {"image": png_path.name, "rois": [roi]}

    roi_path = sample_dir / "roi.json"
    with open(roi_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"{sample_dir.name}: saved {roi} -> {roi_path}")


if __name__ == "__main__":
    paths = config.load_paths()
    ref_spectra_root = Path(paths["ref_spectra_root"])

    for sample_dir in find_sample_dirs(ref_spectra_root):
        label_sample(sample_dir)
