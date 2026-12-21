<div align="center">

# knee-mri

**Multi-label knee MRI abnormality detection — an open-source, runnable prototype**

[![CI](https://github.com/Harishwaran18/probable-dollop/actions/workflows/ci.yml/badge.svg)](https://github.com/Harishwaran18/probable-dollop/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

</div>

> **This is a research prototype, not a medical device.** It is validated on
> synthetic phantoms only. Do not use it for diagnosis.

## Why this exists

A single knee MRI can show a dozen different problems, and reading it is slow,
expert-dependent work. A competition task ("detect a defined set of clinically
important abnormalities on knee MRI examinations", twelve findings, a 77k USD
prize pool) asks for models that act as decision support. The hard parts are
rarely the network — they are the data plumbing, the label bookkeeping, the
multi-sequence handling, the submission contract, and knowing whether a number
is real.

This repository is a complete, tested implementation of that whole pipeline. It
runs end to end on a laptop CPU in minutes because it ships with a synthetic
phantom generator, and it accepts real DICOM/NIfTI data through the same
interface. Everything is Apache-2.0 and structured so other people can improve
one piece at a time.

## What works today

| Capability | Status |
| --- | --- |
| DICOM tree → NIfTI conversion (series classification, slice ordering) | works, tested |
| NIfTI / `.npy` study loading, missing-sequence handling | works, tested |
| Percentile normalisation, resampling, slice sampling, `uint8` cache | works, tested |
| Synthetic phantom generator (3 sequences, 12 findings, slice masks) | works, tested |
| Attention-MIL multi-label model (~317k parameters), CPU training | works, tested |
| Asymmetric loss + optional slice-level deep supervision | works, tested |
| Per-finding ROC-AUC / AP / F1 with tuned thresholds | works, tested |
| Long and wide submission writers + structural validator | works, tested |
| Slice-attention strips and Grad-CAM explanations | works, tested |
| FastAPI demo UI with study browser and file upload | works, tested |
| 54 unit and integration tests, lint, CI, Dockerfile | works, tested |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[app]"

# phantoms -> cache -> train -> metrics -> submission.csv   (~10 min on 4 CPU cores)
python -m knee_mri demo --workdir artifacts/demo

# interactive UI on http://localhost:12000
python -m knee_mri serve --checkpoint artifacts/demo/runs/best.pt \
    --cache artifacts/demo/data/cache --data artifacts/demo/data/synthetic
```

Want it faster? `python -m knee_mri demo --quick` finishes in about 30 seconds
and still writes a valid `submission.csv`. It trains for four epochs, so its
metrics are weak by design — use the full run for the numbers below.

<p align="center">
  <img src="docs/screenshot.png" alt="knee-mri demo UI" width="900">
</p>

## Pipeline

```
DICOM tree ──► convert ──┐
                         ├──► studies/<id>/<sequence>.nii.gz ──► prepare ──► cache/*.npz
synthetic phantoms ──────┘        + labels.csv + splits.csv                  │
                                                                            ▼
                              submission.csv ◄── predict ◄── train ◄── Dataset / attention-MIL
                                    │                        │
                                    └──► explain (attention, Grad-CAM) ◄── serve (FastAPI UI)
```

Each arrow is a CLI subcommand, a Python function and a test.

## Results on synthetic phantoms

Measured with `python -m knee_mri demo` (240 phantom studies, 168/36/36
train/val/test split, 20 epochs, CPU only). **Synthetic data — these numbers
validate the pipeline, not clinical performance.**

| Finding | Test ROC-AUC | Test AP | Test F1 | Prevalence |
| --- | ---: | ---: | ---: | ---: |
| Joint effusion | 1.000 | 1.000 | 1.000 | 0.56 |
| Bone marrow oedema | 1.000 | 1.000 | 1.000 | 0.42 |
| MCL injury | 1.000 | 1.000 | 1.000 | 0.33 |
| Fracture | 1.000 | 1.000 | 1.000 | 0.14 |
| Baker's cyst | 1.000 | 1.000 | 1.000 | 0.19 |
| Osteoarthritis | 0.972 | 0.978 | 0.941 | 0.47 |
| Cartilage defect | 0.922 | 0.948 | 0.917 | 0.61 |
| Medial meniscus tear | 0.872 | 0.760 | 0.750 | 0.33 |
| Patellar tendinopathy | 0.808 | 0.234 | 0.400 | 0.08 |
| Lateral meniscus tear | 0.800 | 0.803 | 0.824 | 0.28 |
| ACL tear | 0.794 | 0.577 | 0.533 | 0.17 |
| LCL injury | 0.629 | 0.376 | 0.500 | 0.22 |
| **Macro average** | **0.900** | **0.806** | **0.822** | |

Validation (36 studies): macro AUC 0.894, mAP 0.824, macro F1 0.817.

Reading the table honestly: easy, high-contrast phantoms (fluid, marrow oedema,
fracture) saturate at 1.000, while the hard ones are exactly the ones a
radiologist also finds subtle — the LCL on the coronal plane (0.629) and ACL
(0.794) are the weakest. A coarse linear probe on the same cache reaches ~0.95
macro AUC, so the remaining gap is model capacity and training time, not data
plumbing. Numbers are single-seed and come from a 36-study test split, so treat
the third decimal as noise.

### Cross-validation

`knee-mri cv` trains one model per fold and scores every study out-of-fold, so
the number below is not the result of a lucky 36-study split. Same phantom
cache, CPU only, three folds, sixteen epochs, two TTA views:

| Recipe | Fold AUCs | OOF macro AUC | OOF macro F1 | OOF mAP |
| --- | --- | ---: | ---: | ---: |
| demo recipe (photometric aug only) | 0.804 / 0.789 / 0.811 | **0.778** | 0.645 | 0.637 |
| + affine, slice and sequence dropout | 0.678 / 0.691 / 0.698 / 0.733 | 0.657 | 0.551 | 0.473 |

Per finding, the out-of-fold spread is wide: fracture 1.000, joint effusion
0.999, bone marrow oedema 0.981 and osteoarthritis 0.940 are essentially solved,
cartilage defects reach 0.820, ACL 0.722, the menisci 0.65-0.66, and the LCL
(0.502) and patellar tendinopathy (0.580) stay near chance at this budget. Those
last two are the findings whose phantom signature is a single low-contrast
ellipse on one plane — more epochs and a pretrained backbone are the fix, not a
different loss.

Two things worth reading from that table. The pooled OOF AUC sits below the
per-fold AUCs because each fold's probabilities are calibrated slightly
differently; averaging the fold AUCs would be the optimistic number, and the
pooled one is what a submission actually gets scored on. And the heavier
augmentation *lowers* phantom accuracy: phantoms encode their findings at fixed
positions and planes, so rotating, shifting and deleting a sequence destroys the
cue. On real MRI the opposite is true — that augmentation is the standard
defence against memorising scanner and positioning artefacts — which is why
`configs/gpu.yaml` turns it on and the phantom config leaves it off.

## Does more data help?

Same model, same configuration, same compute per study; only the number of
training studies changes (80 px, 10 slices, 3 epochs, CPU):

| Train studies | Best val macro AUC | Studies/s |
| --- | ---: | ---: |
| 700 | 0.755 | 19.0 |
| 2,100 | 0.974 | 18.1 |

Three times the data is worth +0.22 macro AUC and costs nothing per study. That
is the point of the loader and cache work: the ceiling here is labelled data,
not throughput. Phantom data again, so the absolute values do not transfer.

Weight EMA, measured on the 168-study demo split over 8 epochs with one seed:
0.759 without it, 0.771 with it. It is on by default and costs one extra model
copy.

## Using real data

The full walkthrough - Kaggle credentials, download, conversion, cross-validated
training and submission - is in [docs/REAL_DATA.md](docs/REAL_DATA.md). The
short version:

```bash
# 1. download + convert + cache in one go (needs ~/.kaggle/kaggle.json)
scripts/kaggle_prepare.sh <competition-slug> data/kaggle

# 2. 5-fold training with a pretrained backbone, OOF thresholds, ensemble submission
python -m knee_mri cv --config configs/gpu.yaml \
    --cache data/kaggle/cache --folds 5 --out runs/cv_real

# 3. score new studies with the tuned thresholds
python -m knee_mri predict --checkpoint runs/cv_real/fold0/best.pt \
    --input data/real_test --out submission.csv \
    --thresholds runs/cv_real/thresholds.json --explain artifacts/explanations
```

`configs/gpu.yaml` uses `efficientnet_b0` with ImageNet weights, mixed
precision, gradient accumulation and affine/masking augmentation. Any of
`scratch`, `resnet18`, `resnet34`, `resnet50`, `efficientnet_b0`,
`convnext_tiny` or `densenet121` works: `--backbone resnet50 --pretrained`.

The dataset contract (`studies/<id>/<sequence>.nii.gz`, `labels.csv`,
`splits.csv`) is documented in [docs/DATA.md](docs/DATA.md). Anything that
respects it works, whether it came from Kaggle, a hospital PACS export or your
own preprocessing.

A [Kaggle notebook](notebooks/kaggle_train.ipynb) runs the same pipeline on a
free GPU if you would rather not provision a machine.

## GPU and bigger datasets

Nothing is CPU-only by construction: the device, the precision and the loader
are chosen at runtime and can be overridden per run.

```bash
knee-mri doctor --cache data/real_cache           # hardware, precision, cache size
knee-mri bench  --config configs/gpu.yaml --cache data/real_cache
knee-mri train  --config configs/gpu.yaml --cache data/real_cache --out runs/gpu
```

* `--device auto|cpu|cuda|cuda:1|mps` (or `KNEE_MRI_DEVICE`) picks the target.
* Mixed precision is automatic: bf16 on Ampere and newer, fp16 with a gradient
  scaler on P100/T4, fp32 on CPU and MPS. `--amp-dtype fp32` turns it off.
* `--workers -1` gives one loader worker per core; pinning and prefetch follow
  the device. `knee-mri prepare --workers 8` parallelises the DICOM decode.
* `--resume` continues from `last.pt`, keeping the optimizer, the LR schedule
  and the best AUC, so a preempted run does not restart from zero.
* Weight EMA (`train.ema_decay`, 0.999 by default) is evaluated next to the raw
  weights every epoch and whichever scores better is what gets saved.
* CUDA is tuned, not assumed: cuDNN autotuning, TF32, pinned memory and
  channels-last are on by default (`--no-tf32` restores exact fp32).
* Large caches can be stored uncompressed (`prepare --no-compress`) and
  memory-mapped (`--mmap`), so workers share pages instead of copying volumes.
* Multi-GPU is DDP through `torchrun`:

```bash
torchrun --standalone --nproc_per_node=2 -m knee_mri train   --config configs/gpu.yaml --cache data/real_cache --out runs/gpu --distributed
```

`scripts/train_gpu.sh` chains doctor, bench and train and switches to `torchrun`
when `NPROC>1`; `CACHE`, `CONFIG`, `OUT`, `WORKERS`, `EPOCHS` and `BATCH`
override everything it decides. A `Dockerfile.gpu` (CUDA 12.4 base) is included. Numbers,
memory budgets and the knobs that matter are in
[docs/SCALING.md](docs/SCALING.md); the NVIDIA stack (TF32, cuDNN, TensorRT,
ONNX export) and why there is no TensorFlow fork are in
[docs/NVIDIA.md](docs/NVIDIA.md).

For serving, `knee-mri export --checkpoint best.pt --out model.onnx --verify`
writes a dynamic-batch ONNX graph, prints the matching `trtexec` command and
checks it against ONNX Runtime (max logit difference ~1e-5).

Measured here, not estimated: 700 studies at 80 px train at 10.4 studies/s on
four CPU cores with two loader workers, and a two-rank gloo run of the same
cache reaches 7.4 studies/s on the 168-study demo split. The GPU numbers in
`docs/SCALING.md` are planning figures to confirm with `knee-mri bench`.

## CLI

| Command | What it does |
| --- | --- |
| `knee-mri synth` | generate phantom studies with labels, splits and slice masks |
| `knee-mri convert` | DICOM tree → canonical NIfTI layout |
| `knee-mri prepare` | normalise / resample / slice-sample into the `uint8` cache |
| `knee-mri train` | fit one model, early stop on validation macro AUC |
| `knee-mri cv` | k-fold training, out-of-fold thresholds, ensembled submission |
| `knee-mri evaluate` | per-finding metrics for a checkpoint and split |
| `knee-mri predict` | score studies, write `submission.csv`, optional explanations |
| `knee-mri demo` | the whole pipeline in one command |
| `knee-mri serve` | FastAPI demo UI on port 12000 |
| `knee-mri info` | summarise a dataset or cache |
| `knee-mri doctor` | hardware, precision and cache readiness |
| `knee-mri export` | ONNX / TorchScript export, with an optional parity check |
| `knee-mri bench` | studies/s and peak memory for a configuration |

`knee-mri <command> --help` documents every flag.

## How the model works

A study is a bag of slices from three fluid-sensitive sequences. A shared 2-D
CNN embeds every slice, a learned sequence embedding tells the model which plane
it is looking at, and attention pooling turns the slices into a per-sequence
study vector. Sequences are concatenated rather than averaged, so a finding
visible on one plane is not diluted by the other two. A linear head outputs 12
logits, trained with asymmetric loss (plus optional slice-level supervision when
masks exist). Details, trade-offs and limitations: [docs/MODEL.md](docs/MODEL.md).

Two things are deliberate:

* **No horizontal flips by default.** A flip swaps medial and lateral, which
  would silently corrupt MCL/LCL and medial/lateral meniscus labels.
* **Attention over slices instead of a 3-D CNN.** It handles variable slice
  counts and missing sequences, runs on a CPU, and hands you a slice-level
  explanation for free.

## Repository layout

```
src/knee_mri/
  labels.py        findings + sequences (single source of truth)
  io.py            DICOM / NIfTI readers, dataset layout, converter
  preprocess.py    normalisation, resampling, cache builder
  synthetic.py     phantom generator (demo + tests)
  data.py          Dataset, augmentation, loaders
  models.py        slice encoder + attention MIL
  losses.py        asymmetric loss, weighted BCE
  metrics.py       AUC / AP / F1, threshold tuning, text report
  train.py         training loop, checkpoints, curves
  infer.py         checkpoint loading, prediction on cache or raw studies
  submission.py    submission writers + validator
  explain.py       attention strips, Grad-CAM
  app/             FastAPI server + single-page UI
configs/           default and quick training configs
tests/             54 tests, including an end-to-end pipeline test
docs/              DATA.md, MODEL.md
```

## Reproduce the tests

```bash
pip install -e ".[dev,app]"
make lint
make test        # ~60 s on CPU, no network, no competition data
```

## Limitations, stated plainly

* Metrics come from phantoms. They show the pipeline learns the injected
  patterns; they say nothing about real knee MRI.
* No 3-D context, no registration between sequences, one volume per sequence.
* `train` tunes thresholds on a single validation split, which is optimistic.
  `cv` tunes them out-of-fold; use it for anything you intend to report.
* Attention and Grad-CAM are debugging aids, not lesion segmentation.
* The demo model is small on purpose. Pretrained backbones are wired up
  (`model.backbone`), but no configuration of this repo has been trained on
  real studies yet.

## Good first issues

- Compare every pretrained backbone on a real dataset and publish the table.
- Multi-seed ensembling on top of the fold ensemble, plus geometric TTA.
- A 3-D encoder over the attention-pooled slice features.
- A `knee-mri audit` command that flags studies with missing sequences, tiny
  slice counts or extreme intensity ranges before training.
- DICOM series classification for scanner-specific descriptions (see
  `tests/test_dicom.py` for the fixture pattern).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). No patient data, no competition data and
no credentials in the repository — the phantom generator exists so that is never
necessary.

## License and citation

Apache-2.0. If you use this in academic work, cite it via
[CITATION.cff](CITATION.cff).

Acknowledgement: the finding set and evaluation style follow the RSNA-style
knee MRI abnormality detection task. This project is not affiliated with RSNA,
Kaggle or the competition organisers.
