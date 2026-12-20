import pytest

from knee_mri.labels import (
    FINDINGS,
    LABEL_INDEX,
    LABELS,
    NUM_LABELS,
    SEQUENCE_KEYS,
    display_name,
    validate_labels,
)


def test_twelve_unique_labels():
    assert NUM_LABELS == 12
    assert len(set(LABELS)) == NUM_LABELS
    assert tuple(f.key for f in FINDINGS) == LABELS


def test_label_index_roundtrip():
    for index, label in enumerate(LABELS):
        assert LABEL_INDEX[label] == index


def test_findings_reference_known_sequences():
    for finding in FINDINGS:
        assert finding.sequences, finding.key
        for sequence in finding.sequences:
            assert sequence in SEQUENCE_KEYS


def test_display_name_falls_back_to_key():
    assert display_name("acl_tear") == "ACL tear"
    assert display_name("not_a_finding") == "not_a_finding"


def test_validate_labels_rejects_mismatch():
    assert validate_labels(list(LABELS)) == LABELS
    with pytest.raises(ValueError):
        validate_labels(list(LABELS[:-1]))
    with pytest.raises(ValueError):
        validate_labels([*LABELS, "extra_finding"])
