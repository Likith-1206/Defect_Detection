"""Extract patch features and compute PaDiM and RGB baseline maps."""
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from .data import PIXEL_GRID


CHANNELS = 32
SEED = 42


class Encoder:
    def __init__(self):
        weights = ResNet18_Weights.DEFAULT
        self.net = resnet18(weights=weights).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        self.channels = np.sort(np.random.default_rng(SEED).choice(448, CHANNELS, replace=False))

    @torch.inference_mode()
    def __call__(self, images):
        batches = []
        model = self.net
        for start in range(0, len(images), 16):
            batch = torch.from_numpy(np.asarray(images[start:start + 16])).permute(0, 3, 1, 2)
            x = (batch.float().div(255) - self.mean) / self.std
            x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
            early = model.layer1(x)
            middle = model.layer2(early)
            late = model.layer3(middle)
            pyramid = [
                F.interpolate(layer, size=(28, 28), mode="bilinear", align_corners=False)
                for layer in (early, middle, late)
            ]
            batches.append(torch.cat(pyramid, dim=1)[:, self.channels].permute(0, 2, 3, 1).numpy())
        return np.concatenate(batches)


def fit_padim(features):
    mean = features.mean(axis=0)
    centered = features - mean
    cov = np.einsum("nhwc,nhwd->hwcd", centered, centered, optimize=True) / (len(features) - 1)
    cov += np.eye(CHANNELS, dtype=np.float32) * 0.05
    return mean, np.linalg.inv(cov)


def padim_maps(features, mean, precision):
    centered = features - mean
    squared_distance = np.einsum("nhwc,hwcd,nhwd->nhw", centered, precision, centered, optimize=True)
    distance = np.sqrt(np.maximum(squared_distance, 0))
    resized = F.interpolate(torch.from_numpy(distance[:, None]), size=(PIXEL_GRID, PIXEL_GRID),
                            mode="bilinear", align_corners=False)[:, 0].numpy()
    return gaussian_filter(resized, sigma=(0, 2, 2))


def baseline_maps(images, template):
    rgb = images.astype(np.float32) / 255
    residual = np.abs(rgb - template).mean(axis=-1)
    pooled = F.avg_pool2d(torch.from_numpy(residual[:, None]), 2)[:, 0].numpy()
    return gaussian_filter(pooled, sigma=(0, 2, 2))
