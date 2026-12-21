# Model

## Problem framing

One study is one multi-label example with 12 binary findings. The label set and
their canonical sequences live in `knee_mri/labels.py`.

```
sag_pd_fs --+
cor_pd_fs --+--> slice sampling (S per sequence) --> shared 2-D CNN --> attention MIL --> 12 logits
ax_t2_fs  --+                                                  |
                                                               +--> per-slice logits (optional supervision)
```

## Preprocessing

1. Robust percentile normalisation per volume (0.5th / 99.5th percentile,
   clipped to `[0, 1]`). MRI has no absolute intensity scale, so this is done
   per volume rather than per dataset.
2. Bilinear resample of every slice to `image_size x image_size`.
3. Evenly spaced slice sampling (`num_slices` per sequence); short stacks repeat
   their edge slices instead of being padded with black.
4. Quantise to `uint8` for the cache.

Horizontal flips are implemented but **off by default**: a flip swaps medial
and lateral, which would corrupt side-specific labels.

## Architecture

| Stage | Detail |
| --- | --- |
| Slice encoder | 6 conv blocks (3x3, BN, ReLU, projection shortcuts), stride 2 three times, global average pool -> `4 * width` features |
| Sequence embedding | learned vector per sequence, added to every slice feature |
| Attention MIL | `Linear -> tanh -> Linear(1)` per slice, softmax **within** each sequence, masked for absent sequences |
| Pooling | attention-pooled + mean-pooled features concatenated |
| Head | dropout + linear -> 12 logits |
| Auxiliary head | linear on slice features -> per-slice logits (used only when slice masks exist) |

With `width=32` the network has ~311k parameters. It is deliberately small: the
point is a clean, fast, inspectable baseline that runs on a laptop CPU.

Why MIL over slices rather than a 3-D CNN: variable slice counts, missing
sequences, cheap inference, and the attention weights are a usable explanation
of *which slices* drove a prediction.

## Loss

Default: asymmetric loss (Ben-Baruch et al., 2020), `gamma_neg=4`,
`gamma_pos=0`, `clip=0.05`, which down-weights the many easy negatives.
`loss: bce` switches to BCE with per-label `pos_weight = negatives/positives`.

When the dataset provides per-slice masks (the synthetic generator does), an
auxiliary slice-level loss with weight `aux_slice_weight` is added. It is
skipped automatically for data without masks.

## Backbones

The slice encoder is swappable. `model.backbone: scratch` is the small
convolutional network used for the phantom demo; any of `resnet18`,
`resnet34`, `resnet50`, `efficientnet_b0`, `convnext_tiny` or `densenet121`
drops in a torchvision model with optional ImageNet weights.

Two details matter:

* the first convolution is rebuilt for one input channel using the **mean** of
  the pretrained RGB kernels, so pretrained features transfer without
  rescaling activations,
* the classifier head is replaced by an identity, and the encoder returns
  pooled features; the MIL head above is unchanged, so attention and Grad-CAM
  keep working.

`model.freeze_epochs: 1` keeps the encoder frozen for the first epoch while the
fresh study head settles, then unfreezes it. Freezing also puts the encoder in
eval mode, so BatchNorm statistics do not drift on small batches.

## Training

AdamW, cosine schedule with one warmup epoch, gradient clipping at 5, early
stopping on validation macro AUC, best checkpoint kept. Everything is controlled
from `configs/*.yaml`.

On GPU, `train.amp` enables mixed precision and `train.accum_steps` raises the
effective batch size without raising memory. Both are no-ops on CPU, so one
config runs anywhere.

### Augmentation

Geometric (`rotation`, `scale`, `translate`) is applied once per study so all
slices share a transform, which keeps the stack coherent. `slice_dropout` zeroes
a contiguous band and `seq_dropout` removes an entire sequence *and* its mask
bit, which teaches the model to answer from two planes when the third is
missing. Masking runs last, so a dropped region is exactly zero rather than
zero plus noise.

### Cross-validation

`knee_mri cv` trains one model per fold, scores every study out-of-fold, tunes
per-label thresholds on those predictions, and averages the fold models over the
test split. That is the recommended path for real data: thresholds tuned on the
same split used for early stopping are optimistic by construction.

## Metrics

Reported per finding and as macro averages: ROC-AUC, average precision, and F1
at the threshold that maximises F1 on the validation split. Thresholds are
written to `metrics_val.json` and reused by the API and by
`predict --thresholds`.

## Explainability

* **Slice attention** - the softmax weights of the MIL pooling, per sequence.
* **Grad-CAM** - gradients of the slice head w.r.t. the last convolutional
  block, upsampled and overlaid on the frame.

Both are debugging aids. Neither is a validated lesion segmentation, and a heat
map that looks plausible is not evidence of correctness.

## Known limitations

* Phantom-only validation: the synthetic generator produces ellipses and
  Gaussian lesions. Good metrics there prove the pipeline works, not that the
  model generalises to patients.
* No 3-D context: a lesion visible only across neighbouring slices is harder to
  detect than with a volumetric encoder.
* One volume per sequence: repeated acquisitions of the same plane are not
  merged.
* No registration: sequences are resampled independently, so anatomy is not
  spatially aligned across planes.
* `train` tunes thresholds on a single validation split, which is optimistic;
  `cv` tunes them out-of-fold.

## Natural next steps

1. Add a light 3-D encoder over the attention-pooled slice features.
2. Multi-seed ensembling on top of the fold ensemble, plus geometric TTA.
3. Label correlation modelling (e.g. a small conditional head); ACL tears and
   effusions co-occur in the phantom generator for exactly this reason.
4. Series-level metadata branch (plane, sequence parameters, scanner) fused with
   the image features.
5. A radiology foundation model as the slice encoder, keeping the MIL head.
