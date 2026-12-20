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

## Training

AdamW, cosine schedule with one warmup epoch, gradient clipping at 5, early
stopping on validation macro AUC, best checkpoint kept. Everything is controlled
from `configs/*.yaml`.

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
* Thresholds are tuned on a single validation split and will be optimistic.

## Natural next steps

1. Swap the slice encoder for a pretrained 2-D backbone (ImageNet or a
   radiology foundation model) and keep the MIL head.
2. Add a light 3-D encoder over the attention-pooled slice features.
3. Multi-seed ensembling plus test-time augmentation with intensity jitter.
4. Label correlation modelling (e.g. a small conditional head); ACL tears and
   effusions co-occur in the phantom generator for exactly this reason.
5. Cross-validation with out-of-fold threshold selection.
