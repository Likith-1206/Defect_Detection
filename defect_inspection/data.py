"""Load MVTec AD images and align ground-truth masks with score maps."""
from PIL import Image
import numpy as np


SIZE = 224
PIXEL_GRID = 112


def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def test_mask(root, path):
    if path.parent.name == "good":
        return np.zeros((PIXEL_GRID, PIXEL_GRID), dtype=bool)
    mask = root / "ground_truth" / path.parent.name / (path.stem + "_mask.png")
    with Image.open(mask) as image:
        return np.asarray(image.convert("L").resize((PIXEL_GRID, PIXEL_GRID), Image.Resampling.NEAREST)) > 0
