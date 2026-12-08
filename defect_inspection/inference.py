"""Inspect an image using previously fitted PaDiM parameters."""
import numpy as np

from .data import load_rgb
from .metrics import image_scores
from .models import padim_maps
from .reporting import save_heatmap


def inspect_image(encoder, image_path, model_path, output):
    rgb = load_rgb(image_path)
    with np.load(model_path) as model:
        maps = padim_maps(encoder([rgb]), model["mean"], model["precision"])
        score = float(image_scores(maps)[0])
        threshold = float(model["threshold"])
    print(f"score={score:.4f} threshold={threshold:.4f} flagged={score > threshold}")
    save_heatmap(output / "prediction_heatmap.png", maps[0])
