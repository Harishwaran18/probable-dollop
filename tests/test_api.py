import re

import pytest
from fastapi.testclient import TestClient

from knee_mri.app.server import create_app
from knee_mri.io import load_study, write_nifti


@pytest.fixture(scope="module")
def client(tiny_checkpoint, tiny_dataset) -> TestClient:
    app = create_app(tiny_checkpoint, tiny_dataset["cache"], tiny_dataset["data"])
    return TestClient(app)


def test_index_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "knee-mri" in response.text
    assert "synthetic phantoms" in response.text


def test_page_ids_referenced_by_script_exist(client):
    """The template and its inline script only talk through element ids."""
    html = client.get("/").text
    referenced = set(re.findall(r'el\("([\w-]+)"\)', html))
    declared = set(re.findall(r'id="([\w-]+)"', html))
    assert referenced, "expected the page script to look up elements"
    assert referenced <= declared, f"script refers to missing ids: {sorted(referenced - declared)}"


def test_health_and_model(client):
    assert client.get("/api/health").json()["status"] == "ok"
    payload = client.get("/api/model").json()
    assert payload["parameters"] > 0
    assert len(payload["labels"]) == 12


def test_studies_listing(client):
    payload = client.get("/api/studies").json()
    assert payload["count"] == 10
    assert payload["studies"][0]["study_id"].startswith("synth_")


def test_predict_study(client):
    study_id = client.get("/api/studies").json()["studies"][0]["study_id"]
    response = client.post(f"/api/predict/{study_id}?explain=true")
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["findings"]) == 12
    assert payload["findings"][0]["probability"] >= payload["findings"][-1]["probability"]
    assert payload["images"], "attention figures expected"
    assert payload["gradcam"] is not None


def test_predict_without_explanations(client):
    study_id = client.get("/api/studies").json()["studies"][0]["study_id"]
    payload = client.post(f"/api/predict/{study_id}?explain=false").json()
    assert "images" not in payload
    assert len(payload["findings"]) == 12


def test_explain_specific_label(client):
    study_id = client.get("/api/studies").json()["studies"][0]["study_id"]
    response = client.post(f"/api/explain/{study_id}/acl_tear")
    assert response.status_code == 200
    assert len(response.json()["png"]) > 500


def test_unknown_study_is_404(client):
    assert client.post("/api/predict/does_not_exist").status_code == 404
    assert client.post("/api/explain/does_not_exist/acl_tear").status_code == 404


def test_upload_nifti(client, tiny_dataset, tmp_path):
    study_dir = sorted((tiny_dataset["data"] / "studies").iterdir())[0]
    study = load_study(study_dir)
    path = tmp_path / "sag_pd_fs.nii.gz"
    write_nifti(path, study.series["sag_pd_fs"])

    with open(path, "rb") as handle:
        response = client.post(
            "/api/predict-upload?explain=true",
            files={"file": ("sag_pd_fs.nii.gz", handle, "application/gzip")},
        )
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["findings"]) == 12
    assert payload["sequences"] == ["sag_pd_fs"]


def test_upload_rejects_unknown_type(client):
    response = client.post(
        "/api/predict-upload", files={"file": ("notes.txt", b"hello", "text/plain")}
    )
    assert response.status_code == 400
