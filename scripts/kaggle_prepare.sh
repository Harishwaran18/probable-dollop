#!/usr/bin/env bash
# Download, convert and cache the Kaggle knee MRI competition data.
#
#   scripts/kaggle_prepare.sh <competition-slug> [workdir]
#
# Requires ~/.kaggle/kaggle.json and accepted competition rules. The raw DICOMs
# are large; delete <workdir> once the cache exists.
set -euo pipefail

COMP="${1:?usage: scripts/kaggle_prepare.sh <competition-slug> [workdir]}"
WORK="${2:-data/kaggle}"
IMAGE_SIZE="${IMAGE_SIZE:-192}"
SLICES="${SLICES:-16}"

if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
  echo "error: ~/.kaggle/kaggle.json not found." >&2
  echo "       create a token at https://www.kaggle.com/settings and move it there." >&2
  exit 1
fi

command -v kaggle >/dev/null 2>&1 || pip install --quiet kaggle

echo "==> downloading competition $COMP into $WORK"
mkdir -p "$WORK"
kaggle competitions download -c "$COMP" -p "$WORK"

echo "==> extracting"
find "$WORK" -maxdepth 1 -name '*.zip' -print0 | while IFS= read -r -d '' archive; do
  unzip -q -o "$archive" -d "$WORK"
done

DICOM_ROOT=""
for candidate in "$WORK/train_series" "$WORK/train" "$WORK"; do
  if [ -d "$candidate" ]; then DICOM_ROOT="$candidate"; break; fi
done
LABELS="$WORK/train.csv"
[ -f "$LABELS" ] || LABELS=""

echo "==> converting DICOM tree $DICOM_ROOT"
python -m knee_mri convert \
  --dicom-root "$DICOM_ROOT" \
  --out "$WORK/real" \
  ${LABELS:+--labels "$LABELS"}

echo "==> building cache (image-size=$IMAGE_SIZE slices=$SLICES)"
python -m knee_mri prepare \
  --data "$WORK/real" \
  --cache "$WORK/cache" \
  --image-size "$IMAGE_SIZE" \
  --slices "$SLICES"

echo "==> done"
echo "    cache: $WORK/cache"
echo "    train: python -m knee_mri cv --config configs/gpu.yaml --cache $WORK/cache --folds 5"
