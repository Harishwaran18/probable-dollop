#!/usr/bin/env bash
# End-to-end demo on synthetic phantoms: data -> train -> submission -> UI.
set -euo pipefail

WORKDIR="${1:-artifacts/demo}"
shift || true

python -m knee_mri demo --workdir "$WORKDIR" "$@"

echo
echo "submission : $WORKDIR/submission.csv"
echo "metrics    : $WORKDIR/runs/metrics_val.json"
echo "UI         : python -m knee_mri serve --checkpoint $WORKDIR/runs/best.pt"
echo "                 --cache $WORKDIR/data/cache --data $WORKDIR/data/synthetic"
