"""Run the normal-only fitting, calibration, and test protocol."""
import numpy as np

from .data import load_rgb, test_mask
from .metrics import measure
from .models import SEED, baseline_maps, fit_padim, padim_maps
from .reporting import plot_examples, plot_metrics, write_csv


CALIBRATION_COUNT = 40


def run_category(root, encoder, out):
    train = sorted((root / "train" / "good").glob("*.png"))
    test = sorted((root / "test").glob("*/*.png"))
    if len(train) < CALIBRATION_COUNT + 10 or not test:
        raise ValueError(f"Missing official training/test PNG files under {root}")
    train = np.random.default_rng(SEED).permutation(train).tolist()
    calibration, fit = train[:CALIBRATION_COUNT], train[CALIBRATION_COUNT:]
    fit_images = np.stack([load_rgb(path) for path in fit])
    cal_images = np.stack([load_rgb(path) for path in calibration])
    test_images = np.stack([load_rgb(path) for path in test])
    labels = np.asarray([path.parent.name != "good" for path in test])
    masks = np.stack([test_mask(root, path) for path in test])
    fit_features, cal_features, test_features = [encoder(x) for x in (fit_images, cal_images, test_images)]
    metrics, predictions = [], []
    for count in (10, 30, len(fit)):
        template = fit_images[:count].astype(np.float32).mean(axis=0) / 255
        mean, precision = fit_padim(fit_features[:count])
        for name, cal_maps, maps in (
            ("RGB template", baseline_maps(cal_images, template), baseline_maps(test_images, template)),
            ("PaDiM", padim_maps(cal_features, mean, precision), padim_maps(test_features, mean, precision)),
        ):
            row, scores, flags = measure(labels, masks, maps, cal_maps)
            metrics.append(dict(category=root.name, normal_fit=count, normal_calibration=len(calibration),
                                method=name, **row))
            for path, flag, score in zip(test, flags, scores):
                predictions.append(dict(category=root.name, normal_fit=count, method=name,
                                        image=str(path.relative_to(root)), label=path.parent.name,
                                        score=float(score), flagged=int(flag)))
            if count == len(fit) and name == "PaDiM":
                np.savez_compressed(out / f"{root.name}_model.npz", mean=mean, precision=precision,
                                    threshold=row["threshold"])
                plot_examples(root.name, test, test_images, masks, maps, scores, flags, labels, out)
    print(root.name, "fit", len(fit), "cal", len(calibration), "test", len(test), flush=True)
    return metrics, predictions



def run_benchmark(encoder, data, categories, output):
    metrics, predictions = [], []
    for category in categories:
        rows, scores = run_category(data / category, encoder, output)
        metrics.extend(rows)
        predictions.extend(scores)
    write_csv(output / "metrics.csv", metrics)
    write_csv(output / "predictions.csv", predictions)
    plot_metrics(metrics, categories, output)
