#!/usr/bin/env bash
# One-command GPU run: check the box, time a step, then train.
#
#   CACHE=data/real_cache OUT=runs/gpu ./scripts/train_gpu.sh
#   NPROC=2 CACHE=data/real_cache ./scripts/train_gpu.sh      # multi-GPU (DDP)
#   EPOCHS=3 BATCH=8 CACHE=data/real_cache ./scripts/train_gpu.sh   # smoke run
#
# Everything the script decides is overridable from the environment; nothing is
# hidden, the three commands it runs are printed before they run.
set -euo pipefail

CONFIG="${CONFIG:-configs/gpu.yaml}"
CACHE="${CACHE:-data/real_cache}"
OUT="${OUT:-runs/gpu}"
NPROC="${NPROC:-1}"
WORKERS="${WORKERS:-}"
EPOCHS="${EPOCHS:-}"
BATCH="${BATCH:-}"

if [[ ! -f "$CACHE/index.csv" ]]; then
  echo "no cache at $CACHE - run: knee-mri prepare --data data/real --cache $CACHE --image-size 192 --workers $(nproc)" >&2
  exit 2
fi

knee-mri doctor --cache "$CACHE"

BENCH_ARGS=(--config "$CONFIG" --cache "$CACHE" --steps 5 --warmup 2)
[[ -n "$WORKERS" ]] && BENCH_ARGS+=(--workers "$WORKERS")
knee-mri bench "${BENCH_ARGS[@]}"

TRAIN_ARGS=(train --config "$CONFIG" --cache "$CACHE" --out "$OUT")
[[ -n "$WORKERS" ]] && TRAIN_ARGS+=(--workers "$WORKERS")
[[ -n "$EPOCHS" ]] && TRAIN_ARGS+=(--epochs "$EPOCHS")
[[ -n "$BATCH" ]] && TRAIN_ARGS+=(--batch-size "$BATCH")

if [[ "$NPROC" -gt 1 ]]; then
  echo "launching $NPROC ranks with torchrun"
  exec torchrun --standalone --nproc_per_node="$NPROC" --module knee_mri "${TRAIN_ARGS[@]}" --distributed
fi

exec knee-mri "${TRAIN_ARGS[@]}"
