# Industrial defect detection with few normal images

A normal-only visual inspection benchmark on MVTec AD bottle (manufactured object) and carpet (texture). The program compares a mean RGB template with a lightweight PaDiM implementation using a frozen ImageNet ResNet-18. No OpenCV is used.

## Code structure

| File | Responsibility |
|---|---|
| `inspect_defects.py` | Script entry point |
| `defect_inspection/cli.py` | Command-line arguments and dispatch |
| `defect_inspection/data.py` | Image and mask loading |
| `defect_inspection/models.py` | Feature extraction, PaDiM, and RGB baseline |
| `defect_inspection/metrics.py` | Score aggregation, calibration, and evaluation |
| `defect_inspection/benchmark.py` | Dataset splits and experiment execution |
| `defect_inspection/inference.py` | Single-image inference with saved model parameters |
| `defect_inspection/reporting.py` | CSVs, charts, and heatmaps |

## Run the benchmark

Use Python 3.10+ and install the matched PyTorch and torchvision wheels for your platform. The initial run downloads the standard ResNet-18 weights if they are absent.

```bash
python -m pip install -r requirements.txt
python inspect_defects.py --data /path/to/mvtec --out results
```

Download bottle and carpet from the [MVTec AD dataset page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad). Extract each category so the root has `bottle/train/good`, `bottle/test`, `bottle/ground_truth`, and the corresponding carpet directories. Dataset images are credited to MVTec AD and released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Example panels contain adapted images and masks under those terms. The full dataset is excluded from this bundle.

## Run one image with a fitted model

```bash
python inspect_defects.py --image /path/to/bottle.png --model results/bottle_model.npz --out demo
```

The command prints the score, threshold, and flag and saves a heatmap. Use the fitted model for the matching product category.

## Method

- Resize images to 224×224. Use RGB pixel residuals from the mean normal image as the baseline.
- Extract features from the first three ResNet stages, resize them to a shared 28×28 grid, and keep a fixed random subset of 32 channels. At each location, fit a Gaussian with a regularized covariance on normal images. The Mahalanobis distance under that distribution gives the anomaly score for a patch. This is a compact adaptation of [PaDiM](https://arxiv.org/abs/2011.08785).
- Upsample PaDiM maps to 112×112, pool RGB residuals to the same map size, and smooth both. The mean of the highest-scoring 1% of positions gives the image score.
- Hold out 40 normal training images per category for threshold calibration. Fit on nested subsets of 10, 30, or all remaining normal images, based on seed 42. Set the threshold to the 39th sorted calibration score for a nominal 5% false-alarm target. The official test set stays separate from fitting and threshold selection.
- Report image AUROC for ranking, pixel AUROC and average precision for localization, and false alarms and recall at the calibrated threshold. Pixel metrics are computed on pooled test pixels at 112×112, including normal images. Pixel average precision depends on the fraction of positive pixels. Counts in the CSV support direct comparisons.
- The example panels show the highest-scoring true positive, lowest-scoring false negative, highest-scoring false positive, and lowest-scoring true negative, when available. The examples are diagnostic picks, and the panels share a color scale within each category.

The 10-image run uses 10 normal images for fitting and another 40 for calibration. Results use one seeded split and two categories. Small clean test sets produce coarse false-alarm rates, and changes in camera or production conditions can change the operating point. The benchmark uses a frozen network pretrained on ImageNet.

## Measured results

| Category | Method | Fit normals | Image AUROC | Pixel AP | Detected defects | False alarms |
|---|---|---:|---:|---:|---:|---:|
| Bottle | RGB template | 169 | .918 | .392 | 24/63 | 0/20 |
| Bottle | PaDiM | 169 | .997 | .688 | 63/63 | 1/20 |
| Carpet | RGB template | 240 | .383 | .141 | 9/89 | 0/28 |
| Carpet | PaDiM | 240 | .933 | .464 | 78/89 | 1/28 |

The small fit with 10 normals and 40 calibration normals achieved AUROC .994 on bottle and .922 on carpet. The full carpet fit detected two more defects with the same number of false alarms. On carpet, four metal contamination samples and four thread samples accounted for eight of the eleven missed defects. The displayed hole example scored 2.418, below the 2.903 threshold. The loose-thread example scored 8.07 and its heatmap follows much of the thread.

The RGB template caught few defects at its calibrated threshold. Its below-chance carpet ranking is consistent with a position-matched pixel template being sensitive to normal texture differences. Benchmarks alone do not establish performance under factory lighting or camera shifts.

The bundled results were produced with Python 3.12, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, NumPy 2.3.5, SciPy 1.17.0, and scikit-learn 1.8.0.
