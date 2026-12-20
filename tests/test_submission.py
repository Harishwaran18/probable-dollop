import numpy as np
import pandas as pd
import pytest

from knee_mri.labels import LABELS
from knee_mri.submission import submission_frame, validate_submission, write_submission

STUDIES = ["s1", "s2"]
PROBS = np.random.default_rng(0).random((2, len(LABELS)))


def test_long_format_shape():
    frame = submission_frame(STUDIES, PROBS)
    assert list(frame.columns) == ["row_id", "probability"]
    assert len(frame) == len(STUDIES) * len(LABELS)
    assert frame.iloc[0]["row_id"] == f"s1_{LABELS[0]}"


def test_wide_format_with_thresholds():
    thresholds = {label: 0.5 for label in LABELS}
    frame = submission_frame(STUDIES, PROBS, wide=True, thresholds=thresholds)
    assert list(frame.columns[:2]) == ["study_id", LABELS[0]]
    assert f"{LABELS[0]}_positive" in frame.columns


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        submission_frame(STUDIES, PROBS[:1])


def test_write_and_validate(tmp_path):
    path = write_submission(STUDIES, PROBS, tmp_path / "submission.csv")
    result = validate_submission(path, expected_studies=STUDIES)
    assert result["valid"], result["problems"]
    assert result["rows"] == len(STUDIES) * len(LABELS)


def test_validation_flags_bad_rows(tmp_path):
    frame = submission_frame(STUDIES, PROBS)
    frame = frame[frame["row_id"] != f"s2_{LABELS[-1]}"]
    path = tmp_path / "submission.csv"
    frame.to_csv(path, index=False)
    result = validate_submission(path, expected_studies=STUDIES)
    assert not result["valid"]
    assert any("missing row_id" in problem for problem in result["problems"])


def test_validation_flags_out_of_range(tmp_path):
    frame = pd.DataFrame({"row_id": [f"s1_{label}" for label in LABELS], "probability": [1.5] * len(LABELS)})
    path = tmp_path / "submission.csv"
    frame.to_csv(path, index=False)
    assert not validate_submission(path)["valid"]
