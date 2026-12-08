"""Write benchmark tables and render diagnostic plots."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_examples(category, paths, images, masks, maps, scores, flags, labels, out):
    examples = []
    for title, condition, highest in (
        ("Detected defect", labels & flags, True),
        ("Missed defect", labels & ~flags, False),
        ("False alarm", ~labels & flags, True),
        ("Accepted normal", ~labels & ~flags, False),
    ):
        candidates = np.flatnonzero(condition)
        if len(candidates):
            rank = np.argmax(scores[candidates]) if highest else np.argmin(scores[candidates])
            examples.append((title, candidates[rank]))
    fig, axes = plt.subplots(len(examples), 3, figsize=(8.4, 2.75 * len(examples)),
                            squeeze=False, layout="constrained")
    color_max = max(float(maps[i].max()) for _, i in examples)
    for row, (title, i) in zip(axes, examples):
        row[0].imshow(images[i])
        row[0].set_title(f"{title}\n{paths[i].parent.name}/{paths[i].name}", fontsize=9)
        row[1].imshow(images[i], extent=(0, 1, 1, 0))
        row[1].imshow(maps[i], extent=(0, 1, 1, 0), cmap="inferno", vmin=0, vmax=color_max, alpha=.62)
        row[1].set_title(f"Anomaly score {scores[i]:.2f}", fontsize=9)
        row[2].imshow(masks[i], cmap="gray", vmin=0, vmax=1)
        row[2].set_title("Ground truth mask", fontsize=9)
        for ax in row:
            ax.set_axis_off()
    fig.suptitle(f"MVTec AD · {category.title()} · PaDiM error analysis")
    fig.savefig(out / f"{category}_examples.png", dpi=150)
    plt.close(fig)


def plot_metrics(rows, categories, out):
    fig, axes = plt.subplots(1, len(categories), figsize=(5 * len(categories), 4), squeeze=False,
                            layout="constrained", sharey=True)
    for ax, category in zip(axes[0], categories):
        for name, style in (("RGB template", "o--"), ("PaDiM", "o-")):
            selected = [r for r in rows if r["category"] == category and r["method"] == name]
            ax.plot([r["normal_fit"] for r in selected], [r["image_auroc"] for r in selected],
                    style, label=name)
        ax.set(title=category.title(), xlabel="Normal fitting images", ylabel="Image AUROC", ylim=(0, 1.03))
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle("Defect ranking by normal training-set size")
    fig.savefig(out / "comparison.png", dpi=170)
    plt.close(fig)


def save_heatmap(path, anomaly_map):
    plt.imsave(path, anomaly_map, cmap="inferno")
