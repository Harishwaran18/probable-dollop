# The GPU stack, and where TensorFlow fits

## The short answer on TensorFlow

This project is PyTorch end to end: the network, the training loop, the
checkpoints the demo server loads, Grad-CAM, the backbones, the tests. Moving to
TensorFlow would mean a second implementation of the model *and* the training
loop *and* the serving path, kept in sync forever, and it would not make the
model more accurate. The accuracy ceiling here is the data and the
architecture, not the framework.

TensorFlow 2.x and PyTorch call the same NVIDIA kernels - cuDNN for
convolutions, cuBLAS for matmuls. On a small 2-D CNN the difference between the
two frameworks is in the noise, while the cost of a rewrite is measured in
weeks. So the answer is not "pick the other framework", it is "use the GPU
properly":

1. Everything on the NVIDIA side that PyTorch leaves off by default is now
   switched on (cuDNN autotune, TF32, bf16/fp16 autocast, channels-last, NCCL).
2. `knee-mri export` writes ONNX. TensorRT consumes it directly, and any
   TensorFlow deployment can consume it through the ONNX import tooling. One
   implementation, any runtime.

If you specifically need a TensorFlow graph, export ONNX and convert it; do not
fork the model.

## What is switched on

| Feature | Setting | Effect |
| --- | --- | --- |
| cuDNN autotune | `train.cudnn_benchmark: true` | picks the fastest convolution algorithm per shape |
| TF32 | `train.tf32: true` | fp32 matmuls and convolutions on tensor cores |
| bf16 autocast | `train.amp_dtype: auto` | 2x tensor-core throughput on Ampere and newer, no scaler needed |
| fp16 + scaler | same | same idea on P100/T4, with `GradScaler` |
| channels-last | `train.channels_last: true` | NHWC memory layout, what tensor cores want |
| pinned memory, prefetch | automatic on CUDA | overlaps host-to-device copies with compute |
| NCCL all-reduce | `--distributed` under `torchrun` | multi-GPU, one process per GPU |
| `torch.compile` | `--compile` | graph capture and kernel fusion (opt-in, slow first step) |
| TensorRT | `knee-mri export` | fp16 engine built from the ONNX graph |
| weight EMA | `train.ema_decay` | free accuracy, one extra model copy |

`train.deterministic: true` turns the autotuner off and asks cuDNN for
reproducible algorithms; expect a slower run.

Nothing here is CUDA-only in the code path: off CUDA every setting degrades to
a no-op, which is how the CPU test suite runs in CI.

## Measure, do not guess

```bash
knee-mri doctor --cache data/real/cache     # device, TF32 state, cache size, deps
knee-mri bench  --config configs/gpu.yaml --cache data/real/cache --steps 10
knee-mri train  --config configs/gpu.yaml --cache data/real/cache --out runs/gpu
```

`bench` reports studies per second, seconds per step and peak VRAM, and writes
the same fields into `run.json`, so a training run can be audited afterwards.
The fields to watch:

* `studies_per_second` - the number that decides how long an epoch takes.
* `peak_memory_gb` - if it is above ~85% of the card, drop `train.batch_size`.
* `cuda.tf32`, `cuda.cudnn_benchmark`, `precision` - what the run actually used.

On a data-starved box the loader, not the GPU, is the bottleneck. Check by
raising `--workers` and re-running `bench`; if throughput does not move, the
GPU is saturated and more workers only add memory pressure.

## Memory budget

Rough figures for this architecture (3 sequences, attention pooling, `width` 32,
`scratch` backbone) at 16 slices:

| Resolution | fp32 batch | bf16/fp16 batch | Notes |
| --- | --- | --- | --- |
| 64 px | 64-96 | 128-192 | fits almost anything |
| 128 px | 16-24 | 32-48 | 8 GB card is enough |
| 192 px | 8-12 | 16-24 | 12 GB and up |

These are starting points, not promises: `knee-mri bench` on your own card beats
any table. A pretrained backbone (ResNet/EfficientNet) multiplies activation
memory by roughly the ratio of parameters, so start at a quarter of the table.

## TensorRT

```bash
knee-mri export --checkpoint runs/gpu/best.pt --out build/model.onnx --verify
# the command prints the exact trtexec line, shapes included:
trtexec --onnx=build/model.onnx --saveEngine=build/model.engine --fp16 ...
```

`--verify` compares ONNX Runtime against PyTorch on random input and prints the
maximum logit difference; anything around `1e-5` is float noise. An engine is
tied to the GPU model, the driver and the TensorRT version, so build it on the
machine that will serve it.

For a 2-D CNN at 64 px the model is small enough that TensorRT mainly helps
batch throughput on the server, not single-study latency. Measure before you
add the dependency.

## What is deliberately not included

* **NVIDIA DALI.** It is the right answer when JPEG/DICOM decode dominates, but
  it needs a GPU to run and cannot be tested in this environment. The cache
  already stores decoded `uint8` volumes, so the loader mostly copies memory.
  If `bench` shows the loader as the bottleneck on a real GPU box, DALI is the
  next step.
* **A TensorFlow implementation.** See above.
* **Automatic mixed-precision for CPU.** Not worth it: this torch build's CPU
  autocast path is slower than fp32 for these shapes.
