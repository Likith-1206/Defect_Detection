"""Aggregate anomaly maps, calibrate thresholds, and measure performance."""
import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


TARGET_FPR = 0.05


def image_scores(maps):
    flat = maps.reshape(len(maps), -1)
    top = math.ceil(flat.shape[1] * 0.01)
    return np.partition(flat, -top, axis=1)[:, -top:].mean(axis=1)


def threshold_from_normals(scores):
    rank = math.ceil((len(scores) + 1) * (1 - TARGET_FPR))
    return float(np.sort(scores)[rank - 1]) if rank <= len(scores) else float("inf")


def measure(labels, masks, maps, calibration):
    threshold = threshold_from_normals(image_scores(calibration))
    scores = image_scores(maps)
    flags = scores > threshold
    good = ~labels
    defect = labels
    row = dict(
        image_auroc=roc_auc_score(labels, scores),
        pixel_auroc=roc_auc_score(masks.ravel(), maps.ravel()),
        pixel_ap=average_precision_score(masks.ravel(), maps.ravel()),
        threshold=threshold,
        tp=int(flags[defect].sum()), fn=int((~flags[defect]).sum()),
        fp=int(flags[good].sum()), tn=int((~flags[good]).sum()),
        recall=float(flags[defect].mean()), false_alarm=float(flags[good].mean()),
    )
    return row, scores, flags
