import json

import numpy as np
import pandas as pd

from knee_mri.infer import load_model, predict_dirs, resolve_input
from knee_mri.labels import LABELS
from knee_mri.metrics import evaluate
from knee_mri.preprocess import load_cache_index
from knee_mri.submission import validate_submission, write_submission


def test_checkpoint_artifacts_exist(tiny_checkpoint):
    from pathlib import Path

    run_dir = Path(tiny_checkpoint).parent
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "history.json").exists()
    assert (run_dir / "metrics_val.json").exists()
    history = json.loads((run_dir / "history.json").read_text())
    assert len(history) >= 1
    assert "val_macro_auc" in history[0]


def test_predict_from_cache_and_submission(tiny_checkpoint, tiny_dataset, tmp_path):
    model, checkpoint = load_model(tiny_checkpoint)
    assert checkpoint["labels"] == list(LABELS)

    index = load_cache_index(tiny_dataset["cache"])
    test_rows = index

    study_dirs = [tiny_dataset["data"] / "studies" / study_id for study_id in test_rows["study_id"]]
    result = predict_dirs(
        model, study_dirs, image_size=40, num_slices=10, batch_size=2
    )
    probabilities = result["probabilities"]
    assert probabilities.shape == (len(study_dirs), len(LABELS))
    assert probabilities.min() >= 0.0 and probabilities.max() <= 1.0

    path = write_submission(result["study_ids"], probabilities, tmp_path / "submission.csv")
    assert validate_submission(path, expected_studies=result["study_ids"])["valid"]

    truth = test_rows[list(LABELS)].to_numpy(float)
    report = evaluate(truth, probabilities)
    assert 0.0 <= report["macro_auc"] <= 1.0


def test_resolve_input_accepts_roots_and_studies(tiny_dataset):
    root = resolve_input(tiny_dataset["data"])
    assert len(root) == 10
    single = resolve_input(sorted((tiny_dataset["data"] / "studies").iterdir())[0])
    assert len(single) == 1


def test_predictions_are_deterministic(tiny_checkpoint, tiny_dataset):
    model, _ = load_model(tiny_checkpoint)
    study_dir = sorted((tiny_dataset["data"] / "studies").iterdir())[0]
    first = predict_dirs(model, [study_dir], image_size=40, num_slices=10)["probabilities"]
    second = predict_dirs(model, [study_dir], image_size=40, num_slices=10)["probabilities"]
    np.testing.assert_allclose(first, second, atol=1e-6)
    assert pd.DataFrame(first).shape == (1, len(LABELS))


def test_demo_cli_runs_end_to_end(tmp_path):
    """`knee-mri demo` is the entry point CI and new users run, so keep it whole.

    The demo shells out to the predict path with a hand-built argument set, which
    is exactly where a new predict flag silently breaks it.
    """
    from knee_mri.cli import main

    workdir = tmp_path / "demo"
    code = main(["demo", "--workdir", str(workdir), "--quick", "--studies", "8", "--epochs", "1"])
    assert code == 0

    submission = workdir / "submission.csv"
    assert submission.exists()
    assert validate_submission(submission)["valid"]
    summary = json.loads((workdir / "summary.json").read_text())
    assert summary["checkpoint"].endswith("best.pt")
    assert (workdir / "runs" / "metrics_val.json").exists()
