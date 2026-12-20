# Contributing

Thanks for taking a look. This repository is meant to be a clean, honest
starting point for a knee MRI reading task, so the bar is "small, tested,
documented" rather than "big".

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,app]"

make lint    # ruff
make test    # pytest, ~1 minute on CPU
make demo    # full pipeline on synthetic phantoms
```

Everything runs on CPU. No GPU and no competition data are required to
contribute; the test suite builds its own tiny phantom dataset.

## Layout

| Path | Purpose |
| --- | --- |
| `src/knee_mri/labels.py` | the single source of truth for findings and sequences |
| `src/knee_mri/io.py` | DICOM / NIfTI readers, dataset layout, manifest validation |
| `src/knee_mri/preprocess.py` | normalisation, resampling, the `uint8` study cache |
| `src/knee_mri/synthetic.py` | phantom generator used for demos and tests |
| `src/knee_mri/data.py` | `Dataset`, augmentation, loaders |
| `src/knee_mri/models.py` | slice encoder + attention MIL |
| `src/knee_mri/losses.py`, `metrics.py` | asymmetric loss, AUC / AP / F1 |
| `src/knee_mri/train.py`, `infer.py` | training loop, checkpoint loading, prediction |
| `src/knee_mri/submission.py` | long / wide submission writers + validator |
| `src/knee_mri/explain.py` | attention strips and Grad-CAM |
| `src/knee_mri/app/` | FastAPI demo UI |
| `tests/` | unit tests plus one end-to-end pipeline test |

## Common changes

**Add or rename a finding.** Edit `FINDINGS` in `labels.py`, then update the
synthetic generator (`PREVALENCE`, `COUPLINGS`, `_inject`) and any docs that
mention the count. `tests/test_labels.py` enforces the twelve-label contract;
change it in the same pull request and explain why in the description.

**Add a sequence.** Add a `Sequence` entry; `SEQUENCE_KEYS` is derived from it.
The cache, model and UI pick it up automatically because they iterate over
`SEQUENCE_KEYS`.

**Change the model.** Keep the forward signature
`forward(image (B,C,S,H,W), seq_mask (B,C)) -> dict` with the keys
`logits`, `slice_logits`, `attention`. `tests/test_model.py` checks the shapes,
the attention normalisation and that absent sequences are ignored.

## Rules

1. **No patient data, no competition data, no credentials** in the repository,
   in issues, or in pull requests. The synthetic generator exists so that this
   is never necessary.
2. Keep the default `python -m knee_mri demo` under a few minutes on a laptop
   CPU. Put long experiments behind a config flag.
3. Every new behaviour needs a test. Tests must exercise real code paths - do
   not mock the model, the loader or the metrics.
4. Do not claim clinical validity. If you report numbers, say which dataset
   produced them and whether it was synthetic.
5. Run `make lint` and `make test` before opening a pull request.

## Reporting issues

Include the command you ran, the full traceback, and the output of
`knee-mri --version`. For data problems, describe the DICOM layout (folder
structure, series descriptions) rather than sharing images.
