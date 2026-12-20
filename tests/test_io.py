import numpy as np
import pytest

from knee_mri.io import (
    discover_study_dirs,
    load_manifest,
    load_study,
    read_nifti,
    read_volume,
    series_summary,
    write_nifti,
)
from knee_mri.labels import LABELS, SEQUENCE_KEYS
from knee_mri.preprocess import prepare_study


def test_nifti_roundtrip(tmp_path):
    volume = np.random.default_rng(0).random((5, 12, 10)).astype(np.float32)
    path = tmp_path / "vol.nii.gz"
    write_nifti(path, volume)
    loaded = read_nifti(path)
    assert loaded.shape == volume.shape
    np.testing.assert_allclose(loaded, volume, atol=1e-5)


def test_read_volume_supports_npy(tmp_path):
    volume = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    path = tmp_path / "vol.npy"
    np.save(path, volume)
    np.testing.assert_allclose(read_volume(path), volume)


def test_load_study_and_prepare(tiny_dataset):
    study_dir = sorted((tiny_dataset["data"] / "studies").iterdir())[0]
    study = load_study(study_dir)
    assert set(study.series) == set(SEQUENCE_KEYS)
    summary = series_summary(study)
    assert summary["missing"] == []

    prepared = prepare_study(study, image_size=32, num_slices=6)
    assert prepared.volume.shape == (len(SEQUENCE_KEYS), 6, 32, 32)
    assert prepared.volume.dtype == np.uint8
    assert prepared.volume.max() <= 255
    assert prepared.present.tolist() == [1, 1, 1]
    assert prepared.mask.shape == (len(SEQUENCE_KEYS), 6, len(LABELS))


def test_missing_sequence_is_padded(tiny_dataset):
    study_dir = sorted((tiny_dataset["data"] / "studies").iterdir())[0]
    study = load_study(study_dir)
    study.series.pop("ax_t2_fs")
    prepared = prepare_study(study, image_size=24, num_slices=4)
    assert prepared.present.tolist() == [1, 1, 0]
    assert prepared.volume[2].max() == 0


def test_manifest_validation(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path)

    (tmp_path / "labels.csv").write_text("study_id,acl_tear\ns1,1\n")
    with pytest.raises(ValueError):
        load_manifest(tmp_path)


def test_discover_study_dirs_rejects_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_study_dirs(tmp_path)
