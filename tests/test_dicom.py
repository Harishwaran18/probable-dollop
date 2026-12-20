import numpy as np
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from knee_mri.io import classify_series, convert_dicom_dataset, read_dicom_series


def _write_slice(path, pixels, depth, study_uid, series_uid, description):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    dataset = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = meta.MediaStorageSOPClassUID
    dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    dataset.Modality = "MR"
    dataset.StudyInstanceUID = study_uid
    dataset.SeriesInstanceUID = series_uid
    dataset.SeriesDescription = description
    dataset.Rows, dataset.Columns = pixels.shape
    dataset.ImagePositionPatient = [0.0, 0.0, float(depth)]
    dataset.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    dataset.InstanceNumber = int(depth) + 1
    dataset.RescaleSlope = 1.0
    dataset.RescaleIntercept = 0.0
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 0
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.PixelData = pixels.astype(np.uint16).tobytes()
    dataset.save_as(str(path), enforce_file_format=True)


def test_read_dicom_series_sorts_by_position(tmp_path):
    study_uid, series_uid = generate_uid(), generate_uid()
    rng = np.random.default_rng(0)
    for depth in (3, 0, 2, 1):
        pixels = np.full((8, 8), depth * 10, dtype=np.uint16) + rng.integers(0, 2, (8, 8))
        _write_slice(tmp_path / f"slice_{depth}.dcm", pixels, depth, study_uid, series_uid, "Sag PD FS")

    volume = read_dicom_series(tmp_path)
    assert volume.shape == (4, 8, 8)
    means = volume.mean(axis=(1, 2))
    assert np.all(np.diff(means) > 5), "slices must be ordered along the normal"


def test_classify_series():
    assert classify_series("Sagittal PD fat sat") == "sag_pd_fs"
    assert classify_series("COR T2 FS") == "cor_pd_fs"
    assert classify_series("AXIAL T2") == "ax_t2_fs"
    assert classify_series("localizer") is None


def test_convert_dicom_dataset(tmp_path):
    source = tmp_path / "dicom"
    (source / "studyA" / "sag").mkdir(parents=True)
    study_uid, series_uid = generate_uid(), generate_uid()
    for depth in range(3):
        _write_slice(
            source / "studyA" / "sag" / f"{depth}.dcm",
            np.full((6, 6), depth + 1, dtype=np.uint16),
            depth,
            study_uid,
            series_uid,
            "Sag PD FS",
        )

    manifest = convert_dicom_dataset(source, tmp_path / "out")
    assert len(manifest) == 1
    assert (tmp_path / "out" / "studies" / study_uid / "sag_pd_fs.nii.gz").exists()


def test_read_dicom_series_rejects_empty_tree(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no readable DICOM"):
        read_dicom_series(tmp_path / "empty")
