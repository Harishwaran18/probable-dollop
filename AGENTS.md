# AGENTS.md

Repository notes for future sessions. Read this before changing code.

## What this repo is

An open-source prototype for multi-label knee MRI abnormality detection
(12 findings, 3 fluid-sensitive sequences). It must stay **runnable end to end
without competition data**: the synthetic phantom generator is the default
dataset, and every test builds its own tiny dataset from it.

## Commands

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,app]"

make lint                 # ruff check .
make test                 # pytest, ~90 s CPU, 95 tests (one launches 2-rank DDP)
python -m knee_mri demo --quick --studies 48 --epochs 2   # ~40 s smoke run
python -m knee_mri demo --workdir artifacts/demo           # full run, ~10 min CPU
python -m knee_mri cv --config configs/quick.yaml --cache artifacts/demo/data/cache \
    --folds 3 --out runs/cv                                # k-fold + ensemble submission
python -m knee_mri serve --checkpoint artifacts/demo/runs/best.pt \
    --cache artifacts/demo/data/cache --data artifacts/demo/data/synthetic

python -m knee_mri doctor --cache artifacts/demo/data/cache   # hardware + cache report
python -m knee_mri bench --cache artifacts/demo/data/cache --steps 3 --warmup 1
python -m torch.distributed.run --standalone --nproc_per_node=2 --module knee_mri \
    train --config configs/quick.yaml --cache artifacts/demo/data/cache \
    --out artifacts/ddp_test --epochs 1 --batch-size 8 --workers 0 --distributed
```

`artifacts/`, `data/`, `runs/` and `*.pt` are gitignored. Never commit generated
data, checkpoints or images derived from real patients.

## Invariants that tests enforce

* `knee_mri/labels.py` is the single source of truth for label order. Everything
  else (cache index, checkpoint, submission, UI) derives from it.
* Model forward signature: `forward(image (B,C,S,H,W), seq_mask (B,C)) -> dict`
  with `logits`, `slice_logits`, `attention`; attention sums to 1 within each
  present sequence and is exactly 0 for absent sequences.
* Submission long format: `row_id = f"{study_id}_{label}"`, `probability` in
  `[0, 1]`, one row per study/label pair, validated by
  `knee_mri.submission.validate_submission`.
* Volumes are `(D, H, W)` in memory and `(H, W, D)` inside NIfTI files.
* Augmentation masks last: an absent sequence is exactly zeros, so masking
  cannot be undone by the noise that was applied before it.

## Real data

`docs/REAL_DATA.md` is the operator guide (Kaggle token, download, convert,
cache, `cv`, submission); `notebooks/kaggle_train.ipynb` is the same path on a
Kaggle GPU. The training code is shared: `train()` accepts explicit
`train_index` / `val_index` so `cv.py` can reuse it unchanged.

* `model.backbone` accepts `scratch` or a torchvision name; `torchvision` is an
  optional extra (`pip install -e ".[backbones]"`) and is only imported when a
  pretrained backbone is requested.
* Pretrained weights are adapted to one channel by averaging the RGB kernels of
  the first convolution. Do not "fix" this to a sum - it rescales activations.
* `train.amp` and `train.accum_steps` are no-ops on CPU by design, so the same
  config runs on a laptop.

## Design decisions worth not undoing

* **No horizontal flips by default** (`data.hflip: 0.0`): flipping swaps medial
  and lateral, which corrupts side-specific labels.
* **Per-sequence features are concatenated, not averaged**, in
  `KneeMRINet.forward`; averaging dilutes plane-specific findings.
* **Attention MIL instead of a 3-D CNN**: variable slice counts, missing
  sequences, CPU inference, and free slice-level explanations.
* **Synthetic phantoms must stay learnable**: a coarse linear probe on the cache
  reaches ~0.95 macro AUC. If you change the generator, re-run that sanity check
  (see the probe snippet in git history / `docs/MODEL.md`).
* Thresholds come from `metrics_val.json` and are reused by the API and by
  `predict --thresholds`.

## Gotchas

* `knee-mri` console script installs to `~/.local/bin` in this sandbox; use
  `python -m knee_mri ...` if it is not on PATH.
* Torch CPU wheels must come from the PyTorch index; the default PyPI wheel is
  the CUDA build and is much larger.
* `create_app` needs `data_root` (or a cache whose parent contains
  `synthetic/`) to resolve study directories for the UI.
* Validation must call the unwrapped module (`base_model`), never the DDP
  wrapper: DDP broadcasts buffers in `forward`, so rank 0 would deadlock
  against the other ranks waiting at `broadcast_bool`.
* This container has a 64 MB `/dev/shm`; `make_loader` detects that and switches
  to the file-system sharing strategy. Batches above ~16 studies still fail, so
  keep `batch_size` small here or raise `--shm-size`.
* No CUDA in the sandbox: the GPU paths (bf16/fp16 autocast, channels-last,
  nccl) are unit tested only where they degrade to no-ops. DDP is verified with
  gloo on CPU.
