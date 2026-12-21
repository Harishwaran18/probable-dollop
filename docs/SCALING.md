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

### Accuracy levers, in the order they pay off

1. **More data.** Everything else is a rounding error next to doubling the
   number of studies with labels. The pipeline is built for it: parallel
   restartable caching, multi-worker loaders, resumable runs.
2. **A pretrained backbone.** `--backbone resnet34 --pretrained` (or
   EfficientNet/ConvNeXt) is worth more than any hyperparameter when the dataset
   is small. Set `model.freeze_epochs` to warm up the head first.
3. **Stratified folds.** `knee-mri cv` now splits per finding, so a label with
   20 positives is not concentrated in one validation fold. Rare-finding AUC and
   the out-of-fold thresholds both get steadier.
4. **Weight EMA.** On by default (`train.ema_decay: 0.999`); the averaged
   weights are validated next to the raw ones every epoch and the better one is
   saved.
5. **TTA at inference.** `--tta 4` averages horizontal flips and small shifts.
   Only enable flips for findings that are not side-specific.
6. **Threshold tuning.** `cv` writes per-label thresholds from out-of-fold
   predictions; `predict --thresholds` uses them. This changes F1 far more than
   it changes AUC.

### Measured: does the data volume actually pay?

Same configuration (`configs/quick.yaml`, `scratch` backbone, 80 px, 10 slices,
batch 8, 2 loader workers, 3 epochs, EMA on), only the number of training
studies changes:

| Train studies | Best val macro AUC | Studies/s | Epoch time |
| --- | --- | --- | --- |
| 700 | 0.7545 | 19.0 | 37 s |
| 2,100 | 0.9739 | 18.1 | 116 s |

Three times the data is worth +0.22 macro AUC at identical per-study cost. That
is the synthetic phantom distribution, so the absolute numbers will not transfer
to real knees, but the shape of the result will: with this architecture the data
volume dominates every hyperparameter.

For reference, 700 studies at 16 slices instead of 10 (60% more compute per
study) reach 0.7716 in the same 3 epochs at 9.0 studies/s.

### Cache layout on very large datasets

The default cache is one compressed `.npz` per study. That is compact, but every
read pays inflate. `prepare --no-compress` writes the volume as a plain `.npy`
next to a small metadata archive, which `--mmap` then memory-maps: workers share
the same pages and the kernel drops cold ones under pressure, so RAM stops
growing with the size of the cache. It costs disk (see the measured table
below).

Measured on a 3,000-study, 80 px, 10-slice cache with two loader workers and
augmentation on, reading 600 studies:

| Layout | Loader throughput | Disk |
| --- | --- | --- |
| compressed `.npz` | 232 studies/s | 513 MB |
| flat `.npy` + `--mmap` | 314 studies/s | 563 MB |

Dropping compression buys 36% loader throughput for 10% more disk. At this size
the page cache holds the whole cache, so `--mmap` adds little on top; it matters
when the cache is larger than RAM, which is the case that motivated it.

### Weight EMA

`train.ema_decay` keeps a shadow copy of the weights updated as
`shadow = decay * shadow + (1 - decay) * weights` with a warmup schedule. Both
the raw and the averaged weights are validated every epoch and the better one is
written to `best.pt` (`weights` in the checkpoint says which). It costs one extra
model copy and one extra validation pass per epoch.

### Containers and `/dev/shm`

Docker gives `/dev/shm` 64 MB by default, and worker processes hand every batch
to the parent through it. `make_loader` handles this in two steps: it switches
to the file-system sharing strategy, then estimates the bytes a prefetch window
needs and shrinks it - first the prefetch factor, then the worker count, then
workers altogether - logging what it did:

```
WARNING | /dev/shm too small for 2 workers at prefetch 2: using 1 workers, prefetch 1
```

That keeps a run alive on a stock container, at some throughput cost. The real
fix is to give the container memory: `docker run --shm-size=8g ...`. If you
still see `unable to allocate shared memory`, lower `train.batch_size` or set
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
