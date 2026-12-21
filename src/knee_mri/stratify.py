"""Multi-label stratification for cross-validation folds.

Uniform shuffling is fine when every finding is common, but a label with 20
positives out of 400 studies can end up with two of them in one validation fold
and none in another. That makes per-fold AUC meaningless and the out-of-fold
thresholds noisy. Iterative stratification (Sechidis et al., 2011) fixes the
cheap way: take the rarest remaining label, hand its studies out to whichever
fold still has the most room, and repeat.
"""

from __future__ import annotations

import numpy as np


def iterative_stratification(
    labels: np.ndarray, n_splits: int, seed: int = 0
) -> list[np.ndarray]:
    """Split row indices into ``n_splits`` folds with balanced label counts."""
    labels = np.asarray(labels, dtype=int)
    if labels.ndim != 2:
        raise ValueError("labels must be a (n_studies, n_labels) matrix")
    n_splits = int(n_splits)
    if n_splits < 2:
        raise ValueError("need at least 2 splits")
    n_studies = labels.shape[0]
    if n_studies < n_splits:
        raise ValueError(f"cannot make {n_splits} folds from {n_studies} studies")

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_studies)
    remaining = list(order)
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    capacity = np.full(n_splits, n_studies / n_splits, dtype=float)

    while remaining:
        counts = labels[remaining].sum(axis=0)
        rarest = int(np.argmax(counts))
        if counts[rarest] == 0:
            break
        members = [row for row in remaining if labels[row, rarest] == 1]
        # hardest studies first: those carrying the most labels
        members.sort(key=lambda row: (-int(labels[row].sum()), int(row)))
        for row in members:
            target = int(np.argmax(capacity))
            folds[target].append(row)
            capacity[target] -= 1.0
            remaining.remove(row)

    # Studies with no positive label at all are interchangeable: spread them out.
    for row in remaining:
        target = int(np.argmax(capacity))
        folds[target].append(row)
        capacity[target] -= 1.0

    return [np.sort(np.asarray(fold, dtype=int)) for fold in folds]
