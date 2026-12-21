# Scaling to bigger data and GPUs

Everything here is the same pipeline as the phantom demo; only the knobs change.
The order that matters: get the data cached, measure the box, then train.

```bash
knee-mri prepare --data data/real --cache data/real_cache --image-size 192 --workers "$(nproc)"
knee-mri doctor --cache data/real_cache
knee-mri bench  --config configs/gpu.yaml --cache data/real_cache
knee-mri train  --config configs/gpu.yaml --cache data/real_cache --out runs/gpu
```

`scripts/train_gpu.sh` runs doctor, bench and train in one go, and switches to
`torchrun` when `NPROC` is above 1.

## What the pipeline does on its own

| Knob | Default | What it does |
| --- | --- | --- |
| `train.device` | `auto` | `cuda` if present, else `mps`, else `cpu`. `--device cuda:1` and `KNEE_MRI_DEVICE` override it. |
| `train.amp` / `amp_dtype` | `true` / `auto` | bf16 on Ampere and newer (no gradient scaler), fp16 + scaler on P100/T4, fp32 on CPU/MPS. |
| `train.channels_last` | `true` | NHWC conv layout, which is what tensor cores want. Applied on CUDA only. |
| `data.num_workers` | `0` | `-1` means one worker per core; pinning and prefetch switch on with CUDA. |
| `data.prefetch_factor` | `2` | Batches queued per worker; raise to 4 when the loader is the bottleneck. |
| `train.accum_steps` | `1` | Effective batch = `batch_size × accum_steps × world_size`. |
| `train.compile` | `false` | `torch.compile`; worth 10-20% once shapes are stable. |
| `train.save_every` | `1` | Writes `last.pt` (weights + optimizer + scheduler) every N epochs for `--resume`. |
| `prepare --workers` | `0` | Parallel DICOM decoders. Existing shards are skipped, so it is restartable. |

## Single GPU

Start from `configs/gpu.yaml` (192 px, 16 slices, `efficientnet_b0`, batch 4 ×
accum 2). If `knee-mri bench` reports a peak well under the card's VRAM, raise
`train.batch_size` and lower `accum_steps` to keep the effective batch the same.

Rough expectations for the full dataset (~4,400 studies, 16 slices at 192 px,
`efficientnet_b0`). These are planning numbers, not measurements: verify with
`knee-mri bench` before trusting them.

| Card | VRAM | Batch | Precision | Step time (estimate) | Epoch (estimate) |
| --- | --- | --- | --- | --- | --- |
| T4 | 16 GB | 4 | fp16 + scaler | 0.35 s | ~6 min |
| P100 | 16 GB | 4 | fp16 + scaler | 0.30 s | ~5 min |
| L4 / A10 | 24 GB | 8 | bf16 | 0.20 s | ~3.5 min |
| A100 40 GB | 40 GB | 16 | bf16 | 0.10 s | ~2 min |

Cache sizing is the other constraint: one study is `3 × 16 × 192 × 192` uint8
plus masks, about 1.8 MB compressed. 4,400 studies is roughly 8 GB, so keep the
cache on a fast local disk and not on a network mount.

### Containers and `/dev/shm`

Docker gives `/dev/shm` 64 MB by default, which one batch of volumes can fill.
`make_loader` detects a small tmpfs and switches to the file-system sharing
strategy, but the real fix is to give the container more memory:
`docker run --shm-size=8g ...`. If you still see
`unable to allocate shared memory`, lower `train.batch_size` or set
`KNEE_MRI_SHARING_STRATEGY=file_descriptor`.

## Multiple GPUs

DDP is one flag plus `torchrun`:

```bash
torchrun --standalone --nproc_per_node=2 -m knee_mri train \
  --config configs/gpu.yaml --cache data/real_cache --out runs/gpu --distributed
```

Rank 0 owns validation, checkpoints and reports; the early-stopping decision is
broadcast so all ranks exit together. The effective batch multiplies by the
world size, so halve `train.lr`'s warmup or reduce `accum_steps` when you scale
out. Cross-validation is not distributed: run folds on separate GPUs with
`CUDA_VISIBLE_DEVICES` instead.

## Resuming a long run

```bash
knee-mri train --config configs/gpu.yaml --cache data/real_cache --out runs/gpu --resume
```

`last.pt` holds weights, optimizer and scheduler; `best.pt` holds the best
weights only. Resuming restores the epoch counter, the LR schedule position and
the best AUC, so the run continues instead of restarting.

## Docker

```bash
docker build -f Dockerfile.gpu -t knee-mri:gpu .
docker run --gpus all --shm-size=8g -it --rm \
  -v "$PWD/data:/app/data" -v "$PWD/runs:/app/runs" knee-mri:gpu \
  train --config configs/gpu.yaml --cache data/real_cache --out runs/gpu
```

## Measured on the CPU demo box

For reference, the 4-core CPU box used for development reports:

| Configuration | studies/s | s per epoch (168 studies) |
| --- | --- | --- |
| scratch backbone, fp32, batch 16, 0 workers | 5.8 | 29 |
| scratch backbone, fp32, batch 8, 2 ranks (DDP, gloo) | 7.4 | 23 |

That is the shape of the win to expect from DDP on CPU-only hardware; on GPU
the same change is closer to a linear speedup because the step is compute bound.
