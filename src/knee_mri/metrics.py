"""Evaluation metrics for multi-label knee MRI reading.

Two numbers matter for a competition submission:

* macro ROC-AUC - threshold free, the usual ranking metric,
* mean per-label F1 at a tuned threshold - what a radiologist-facing report
  would actually consume.

Both are reported per finding so a weak label is visible instead of being
hidden inside an average.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from knee_mri.labels import LABELS, display_name


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def best_threshold(y_true: np.ndarray, y_score: np.ndarray, grid: int = 91) -> tuple[float, float]:
    """Threshold maximising F1 on the provided split."""
    if len(np.unique(y_true)) < 2:
        return 0.5, float("nan")
    candidates = np.linspace(0.05, 0.95, grid)
    scores = [f1_score(y_true, (y_score >= t).astype(int), zero_division=0) for t in candidates]
    index = int(np.argmax(scores))
    return float(candidates[index]), float(scores[index])


def evaluate(
    y_true: np.ndarray,
    y_score: np.ndarray,
    labels: tuple[str, ...] = LABELS,
) -> dict[str, object]:
    """Per-label and macro metrics for ``y_true`` / ``y_score`` of shape (N, L)."""
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.shape != y_score.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_score.shape}")

    per_label: dict[str, dict[str, float]] = {}
    thresholds: dict[str, float] = {}
    for index, label in enumerate(labels):
        truth, score = y_true[:, index], y_score[:, index]
        threshold, f1 = best_threshold(truth, score)
        thresholds[label] = threshold
        per_label[label] = {
            "name": display_name(label),
            "auc": _safe_auc(truth, score),
            "average_precision": _safe_ap(truth, score),
            "f1": f1,
            "threshold": threshold,
            "prevalence": float(truth.mean()) if truth.size else float("nan"),
        }

    aucs = [v["auc"] for v in per_label.values() if np.isfinite(v["auc"])]
    aps = [v["average_precision"] for v in per_label.values() if np.isfinite(v["average_precision"])]
    f1s = [v["f1"] for v in per_label.values() if np.isfinite(v["f1"])]

    return {
        "num_samples": int(y_true.shape[0]),
        "macro_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "mean_average_precision": float(np.mean(aps)) if aps else float("nan"),
        "macro_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "per_label": per_label,
        "thresholds": thresholds,
    }


def apply_thresholds(y_score: np.ndarray, thresholds: dict[str, float], labels=LABELS) -> np.ndarray:
    cutoffs = np.array([thresholds[label] for label in labels], dtype=float)
    return (np.asarray(y_score) >= cutoffs[None, :]).astype(int)


def format_report(report: dict[str, object]) -> str:
    """Render a metrics report as an aligned text table."""
    lines = [
        f"studies           : {report['num_samples']}",
        f"macro ROC-AUC     : {report['macro_auc']:.4f}",
        f"mean average prec : {report['mean_average_precision']:.4f}",
        f"macro F1          : {report['macro_f1']:.4f}",
        "",
        f"{'finding':<26}{'AUC':>7}{'AP':>8}{'F1':>8}{'thr':>7}{'prev':>7}",
        "-" * 63,
    ]
    per_label = report["per_label"]  # type: ignore[assignment]
    for values in sorted(per_label.values(), key=lambda item: -item["auc"]):
        lines.append(
            f"{values['name']:<26}{values['auc']:>7.3f}{values['average_precision']:>8.3f}"
            f"{values['f1']:>8.3f}{values['threshold']:>7.2f}{values['prevalence']:>7.2f}"
        )
    return "\n".join(lines)
