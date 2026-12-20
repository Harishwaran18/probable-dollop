# Training on real knee MRI data

The repository ships synthetic phantoms because the real dataset cannot be
redistributed and does not fit on a laptop. Everything downstream of the data
loader is real: the same `prepare`, `train` and `cv` commands consume either
source. This page is the path from the Kaggle competition data to a submission
file.

Read the [model notes](MODEL.md) first if you want the design rationale.

## What you need

| Requirement | Why |
| --- | --- |
| Kaggle account with the competition rules accepted | the data is gated |
| `kaggle.json` API token | `kaggle` CLI authentication |
| Several hundred GB of free disk | raw DICOMs, plus the prepared cache |
| One 16 GB GPU (T4 / P100 / A10) | CPU training is possible but ~50x slower |

The prepared cache is roughly 2 MB per study at `--image-size 192 --slices 16`,
so about 8 GB for 4,400 studies. Budget the raw DICOMs separately - they are
much larger, and you can delete them once `convert` has run.

## 1. Authenticate

```bash
pip install kaggle
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

## 2. Download

Use the slug from the competition URL, `https://www.kaggle.com/competitions/<slug>`.
If you do not have it to hand, ask the API once you are authenticated:

```bash
kaggle competitions list -s "knee mri"
```

Then download and unpack:

```bash
export COMP=<slug>
kaggle competitions download -c "$COMP" -p data/kaggle
cd data/kaggle && unzip -q '*.zip' && cd -
```

## 3. Convert DICOM to the NIfTI layout

```bash
python -m knee_mri convert \
    --dicom-root data/kaggle/train_series \
    --out data/real \
    --labels data/kaggle/train.csv
```

`convert` reads the DICOM headers, groups files by study and series, and keeps
one series per canonical key (`sag_pd_fs`, `cor_pd_fs`, `ax_t2_fs`) - the one
with the most slices. `--labels` filters to studies that have ground truth.
Pass `--max-studies 200` for a first run to check the whole path cheaply.

## 4. Build the training cache

```bash
python -m knee_mri prepare --data data/real --cache data/real_cache \
    --image-size 192 --slices 16
```

Each study becomes one compressed `.npz`: three sequences, sixteen slices,
percentile-normalised and resized. The labels CSV is carried into
`index.csv`, which is what the training code reads.

## 5. Train with cross-validation

```bash
python -m knee_mri cv \
    --config configs/gpu.yaml \
    --cache data/real_cache \
    --folds 5 \
    --out runs/cv_real
```

`configs/gpu.yaml` is the real-data recipe: `efficientnet_b0` with ImageNet
weights, mixed precision, gradient accumulation, affine and masking
augmentation, and three TTA views. The `cv` command:

* trains one model per fold, early stopping on validation macro AUC,
* scores every study out-of-fold, so thresholds are tuned on data the model
  never saw,
* averages the fold models over the test split and writes `submission.csv`.

Artifacts land in `runs/cv_real/`:

| File | Contents |
| --- | --- |
| `fold<k>/best.pt` | fold checkpoint (weights + model kwargs + config) |
| `oof_predictions.csv` | out-of-fold probabilities for every study |
| `oof_metrics.json` | per-label AUC, AP, F1 and tuned threshold |
| `thresholds.json` | thresholds to reuse at inference |
| `cv_summary.json` | fold AUCs, mean, submission path |
| `submission.csv` | long format `row_id, probability` |

## 6. Predict on unseen studies

```bash
python -m knee_mri predict \
    --checkpoint runs/cv_real/fold0/best.pt \
    --cache data/real_cache \
    --split test \
    --out submission.csv \
    --thresholds runs/cv_real/thresholds.json \
    --wide
```

For raw DICOM directories instead of a cache, drop `--cache` and pass
`--input <study dir or dataset root>`.

## Choosing a backbone

```bash
python -m knee_mri train --backbone efficientnet_b0 --pretrained ...
```

Supported: `scratch` (the default small CNN), `resnet18`, `resnet34`,
`resnet50`, `efficientnet_b0`, `convnext_tiny`, `densenet121`. Pretrained
weights are adapted to single-channel MRI by averaging the RGB kernels of the
first convolution, so nothing is thrown away.

With a pretrained backbone, keep `model.freeze_epochs: 1` so the new head warms
up before the encoder starts moving, and use a lower learning rate
(`2e-4` rather than `2e-3`).

## What this pipeline will not do

Be realistic about the gap to a competition-winning solution:

* the model is slice-level MIL over three sequences, not a 3D or 2.5D
  volumetric network with per-series models,
* there is no series-metadata branch and no test-time model soup,
* one backbone per fold, no ensembling across architectures,
* thresholds come from out-of-fold predictions on the public training set,
  which is close to but not identical to the private test distribution.

A carefully tuned single model of this shape is a solid baseline. It is not a
leaderboard winner, and the difference is compute, not cleverness.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| CUDA out of memory | lower `train.batch_size`, then `data.num_slices`, then `data.image_size` |
| `num_workers` errors in a notebook | set `data.num_workers: 0` |
| Training is slow | confirm `train.amp: true` and that `device=cuda` appears in the log |
| AUC stuck near 0.5 | check `index.csv` label columns are populated; a silent all-zero label column produces exactly this |
| `convert` finds no studies | the DICOM tree must contain `Modality == MR`; pass `--max-studies 5` and inspect the manifest |
