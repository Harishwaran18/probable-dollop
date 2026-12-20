# Data

The prototype never ships real images. It ships a generator, a converter and a
strict on-disk contract, so a real dataset drops in without code changes.

## Canonical layout

```
<root>/
  studies/
    <study_id>/
      sag_pd_fs.nii.gz      # one file per sequence: .nii.gz, .nii or .npy
      cor_pd_fs.nii.gz
      ax_t2_fs.nii.gz
      masks.npz             # optional, keys = sequence, values (D, L) uint8
  labels.csv                # study_id, acl_tear, ..., osteoarthritis  (0/1)
  splits.csv                # study_id, split in {train, val, test}
```

* Volumes are 3-D `(slices, rows, columns)`; the slice axis is first in memory.
* Missing sequences are allowed. Omit the file and the pipeline pads that
  channel with zeros and sets the availability mask to 0.
* `labels.csv` must contain **every** label column, in any order. Column names
  are validated against `knee_mri.labels.LABELS`, and the order used by the
  model always comes from that module.
* `splits.csv` is optional. Without it every study is treated as `train`.

## From a Kaggle DICOM dataset

```bash
knee-mri convert --dicom-root /path/to/kaggle/train_series \
                 --out data/real \
                 --labels /path/to/train.csv
```

The converter:

1. groups files by `StudyInstanceUID` and `SeriesInstanceUID`,
2. maps `SeriesDescription` (or the slice orientation) to
   `sag_pd_fs` / `cor_pd_fs` / `ax_t2_fs` with `knee_mri.io.classify_series`,
3. keeps the longest series per sequence, sorts slices along the slice normal
   (`ImagePositionPatient · normal`), applies `RescaleSlope/Intercept`, and
   writes `studies/<StudyInstanceUID>/<sequence>.nii.gz`,
4. copies the matching rows of `labels.csv`.

Series descriptions differ between scanners, so **check the mapping** on a few
studies before training:

```bash
knee-mri info --data data/real
```

If a site names series differently, extend `classify_series` (it is a pure
function) and add a test with the new description.

## Preparing the cache

```bash
knee-mri prepare --data data/real --cache data/real_cache --image-size 128 --slices 24
```

`prepare` performs percentile normalisation, bilinear resampling and
evenly-spaced slice sampling, then stores compact `uint8` tensors:

```
cache/<study_id>.npz   vol (C,S,H,W) uint8 | present (C,) | mask (C,S,L) | has_mask
cache/index.csv        study_id + labels + split
cache/cache_meta.json  image_size, num_slices, sequences, counts
```

Training reads only the cache, so an epoch is I/O light and the same cache can
be reused across model variants.

## Privacy and licensing

Competition and hospital data are governed by their own terms. Do not commit
images, derived arrays, or anything that could re-identify a patient. DICOM
headers carry identifiers: if you need to share a study for debugging, strip
the headers first, and prefer describing the problem instead.
