import numpy as np

from knee_mri.labels import LABELS
from knee_mri.metrics import apply_thresholds, best_threshold, evaluate, format_report


def test_perfect_predictions():
    rng = np.random.default_rng(0)
    truth = (rng.random((200, len(LABELS))) > 0.5).astype(float)
    scores = truth * 0.8 + 0.1
    report = evaluate(truth, scores)
    assert report["macro_auc"] == 1.0
    assert report["macro_f1"] > 0.99
    assert set(report["per_label"]) == set(LABELS)


def test_inverted_predictions_score_zero():
    truth = np.array([[1.0, 0.0]] * 20 + [[0.0, 1.0]] * 20)
    scores = 1.0 - truth
    report = evaluate(truth, scores, labels=("acl_tear", "mcl_injury"))
    assert report["macro_auc"] == 0.0


def test_constant_labels_are_nan_not_crash():
    truth = np.zeros((20, 2))
    scores = np.random.default_rng(0).random((20, 2))
    report = evaluate(truth, scores, labels=("acl_tear", "mcl_injury"))
    assert np.isnan(report["per_label"]["acl_tear"]["auc"])
    assert np.isnan(report["macro_auc"])


def test_thresholds_binarise_scores():
    truth = np.array([0, 0, 1, 1, 1, 0])
    scores = np.array([0.1, 0.2, 0.75, 0.8, 0.9, 0.3])
    threshold, f1 = best_threshold(truth, scores)
    assert f1 == 1.0
    assert threshold <= 0.75
    predicted = apply_thresholds(scores[:, None], {"acl_tear": threshold}, labels=("acl_tear",))
    assert predicted[:, 0].tolist() == truth.tolist()


def test_report_contains_readable_names():
    truth = np.array([[1.0, 0.0]] * 10)
    scores = np.array([[0.9, 0.1]] * 10)
    report = evaluate(truth, scores, labels=("acl_tear", "mcl_injury"))
    text = format_report(report)
    assert "ACL tear" in text
    assert "macro ROC-AUC" in text
