"""FastAPI demo application.

Two jobs: make the model inspectable (per-finding probabilities, slice
attention, Grad-CAM) and make it testable on a new study without writing code.

Run with::

    knee-mri serve --checkpoint artifacts/demo/runs/best.pt --cache artifacts/demo/data/cache
"""

from __future__ import annotations

import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from knee_mri import __version__
from knee_mri.explain import attention_figure, figure_to_base64, gradcam, gradcam_figure
from knee_mri.infer import findings_for_study, load_model, predict_studies
from knee_mri.io import Study, classify_series, load_study, read_dicom_series, read_volume
from knee_mri.labels import FINDING_BY_KEY, LABELS, SEQUENCE_KEYS, display_name
from knee_mri.models import count_parameters
from knee_mri.preprocess import prepare_study
from knee_mri.utils import get_logger, read_json

LOGGER = get_logger(__name__)
TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


def _load_thresholds(checkpoint_path: Path) -> dict[str, float]:
    for name in ("metrics_val.json", "thresholds.json"):
        candidate = checkpoint_path.parent / name
        if candidate.exists():
            payload = read_json(candidate)
            thresholds = payload.get("thresholds") or payload
            if isinstance(thresholds, dict) and thresholds:
                return {str(key): float(value) for key, value in thresholds.items()}
    return {label: 0.5 for label in LABELS}


def _study_from_upload(filename: str, payload: bytes) -> tuple[Study, list[str]]:
    """Turn an uploaded NIfTI volume, DICOM file or DICOM zip into a study."""
    notes: list[str] = []
    name = filename.lower()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        target = tmp_dir / Path(filename).name
        target.write_bytes(payload)

        if name.endswith(".zip"):
            extract_dir = tmp_dir / "dicom"
            with zipfile.ZipFile(target) as archive:
                archive.extractall(extract_dir)
            series: dict[str, np.ndarray] = {}
            for directory in sorted({p.parent for p in extract_dir.rglob("*") if p.is_file()}):
                try:
                    volume = read_dicom_series(directory)
                except Exception:
                    continue
                key = classify_series(directory.name)
                if key is None:
                    key = SEQUENCE_KEYS[len(series) % len(SEQUENCE_KEYS)]
                    notes.append(f"'{directory.name or 'root'}' mapped to {key} (no plane in the name)")
                series.setdefault(key, volume)
            if not series:
                raise HTTPException(status_code=400, detail="no readable DICOM series in the archive")
            return Study(study_id="upload", series=series), notes

        if name.endswith((".dcm", ".dicom", ".ima")):
            single = tmp_dir / "series"
            single.mkdir()
            shutil.copy(target, single / "slice.dcm")
            notes.append("single DICOM file: one slice, mapped to sag_pd_fs")
            return Study(study_id="upload", series={"sag_pd_fs": read_dicom_series(single)}), notes

        if name.endswith((".nii", ".nii.gz", ".npy")):
            volume = read_volume(target)
            key = classify_series(Path(filename).stem)
            if key is None:
                key = "sag_pd_fs"
                notes.append("no plane in the file name: mapped to sag_pd_fs")
            return Study(study_id="upload", series={key: volume}), notes

    raise HTTPException(
        status_code=400,
        detail="unsupported file type: upload .nii.gz, .npy, .dcm or a DICOM .zip",
    )


def create_app(
    checkpoint_path: str | Path,
    cache_dir: str | Path | None = None,
    data_root: str | Path | None = None,
) -> FastAPI:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    cache_dir = Path(cache_dir) if cache_dir else None

    model, checkpoint = load_model(checkpoint_path)
    thresholds = _load_thresholds(checkpoint_path)
    data_config = (checkpoint.get("config") or {}).get("data", {})
    image_size = int(data_config.get("image_size", 64))
    num_slices = int(data_config.get("num_slices", 16))
    device = torch.device("cpu")

    if data_root is None:
        candidate = cache_dir.parent / "synthetic" if cache_dir else Path("data/synthetic")
        data_root = candidate if candidate.exists() else Path("data/synthetic")
    studies_root = Path(data_root) / "studies"

    studies: list[dict[str, str]] = []
    if cache_dir and (cache_dir / "index.csv").exists():
        index = pd.read_csv(cache_dir / "index.csv")
        index["study_id"] = index["study_id"].astype(str)
        if "split" not in index:
            index["split"] = "unknown"
        index = index.sort_values(["split", "study_id"])
        studies = index[["study_id", "split"]].to_dict("records")

    metrics: dict[str, object] = {}
    for name in ("metrics_val.json", "metrics_test.json"):
        candidate = checkpoint_path.parent / name
        if candidate.exists():
            payload = read_json(candidate)
            metrics = {
                "split": name.replace("metrics_", "").replace(".json", ""),
                "macro_auc": round(float(payload.get("macro_auc", float("nan"))), 4),
                "macro_f1": round(float(payload.get("macro_f1", float("nan"))), 4),
            }
            break

    app = FastAPI(title="knee-mri", version=__version__)

    def _series_from_prepared(prepared) -> dict[str, np.ndarray]:
        return {
            key: prepared.volume[index].astype(np.float32) / 255.0
            for index, key in enumerate(SEQUENCE_KEYS)
            if prepared.present[index]
        }

    def _explain(prepared, attention: np.ndarray, probabilities: np.ndarray) -> dict[str, object]:
        started = time.time()
        series = _series_from_prepared(prepared)
        images = []
        for index, key in enumerate(SEQUENCE_KEYS):
            if key not in series:
                continue
            figure = attention_figure(
                series[key], attention[index], title=key.replace("_", " "), max_slices=6
            )
            images.append(
                {"key": key, "title": key.replace("_", " "), "png": figure_to_base64(figure)}
            )

        gradcam_payload = None
        image = torch.from_numpy(prepared.volume.astype(np.float32) / 255.0)[None]
        for label_index in np.argsort(-probabilities)[:3]:
            label = LABELS[int(label_index)]
            finding = FINDING_BY_KEY.get(label)
            candidates = [key for key in (finding.sequences if finding else SEQUENCE_KEYS) if key in series]
            if not candidates:
                continue
            sequence = candidates[0]
            seq_index = SEQUENCE_KEYS.index(sequence)
            slice_index = int(np.argmax(attention[seq_index]))
            try:
                cam = gradcam(model, image, int(label_index), seq_index, slice_index)
            except Exception as error:  # pragma: no cover - visualisation is best effort
                LOGGER.warning("grad-cam failed: %s", error)
                break
            figure = gradcam_figure(
                series[sequence],
                cam,
                slice_index,
                label,
                title=f"{display_name(label)} · {sequence.replace('_', ' ')} · slice {slice_index}",
            )
            gradcam_payload = {
                "label": label,
                "name": display_name(label),
                "sequence": sequence,
                "slice": slice_index,
                "png": figure_to_base64(figure),
            }
            break

        return {
            "images": images,
            "gradcam": gradcam_payload,
            "explain_seconds": round(time.time() - started, 2),
        }

    def _predict_prepared(prepared, study_id: str, explain: bool, notes: list[str] | None = None):
        started = time.time()
        result = predict_studies(model, [prepared], device=device)
        probabilities = result["probabilities"][0]
        payload: dict[str, object] = {
            "study_id": study_id,
            "findings": findings_for_study(probabilities, thresholds),
            "elapsed": round(time.time() - started, 3),
            "notes": notes or [],
        }
        if explain:
            payload.update(_explain(prepared, result["attention"][0], probabilities))
        return payload

    def _study_dir(study_id: str) -> Path:
        directory = studies_root / study_id
        if not directory.exists():
            raise HTTPException(status_code=404, detail=f"study {study_id} not found in {studies_root}")
        return directory

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        return TEMPLATES.TemplateResponse(
            request,
            "index.html",
            {
                "version": __version__,
                "num_studies": len(studies),
                "metrics": metrics,
                "parameters": f"{count_parameters(model):,}",
                "has_cache": bool(studies),
            },
        )

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "version": __version__, "checkpoint": str(checkpoint_path)}

    @app.get("/api/model")
    def model_info() -> dict[str, object]:
        return {
            "checkpoint": str(checkpoint_path),
            "version": __version__,
            "labels": list(LABELS),
            "parameters": count_parameters(model),
            "image_size": image_size,
            "num_slices": num_slices,
            "metrics": metrics,
            "thresholds": thresholds,
            "trained_epoch": checkpoint.get("epoch"),
            "num_studies": len(studies),
        }

    @app.get("/api/studies")
    def list_studies(limit: int = 200) -> dict[str, object]:
        return {"count": len(studies), "studies": studies[:limit]}

    @app.post("/api/predict/{study_id}")
    def predict(study_id: str, explain: bool = True) -> dict[str, object]:
        study = load_study(_study_dir(study_id), study_id=study_id)
        prepared = prepare_study(study, image_size=image_size, num_slices=num_slices)
        return _predict_prepared(prepared, study_id, explain)

    @app.post("/api/predict-upload")
    async def predict_upload(file: UploadFile = File(...), explain: bool = True) -> dict[str, object]:
        payload_bytes = await file.read()
        if len(payload_bytes) > 200 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="file too large (200 MB limit)")
        study, notes = _study_from_upload(file.filename or "upload.nii.gz", payload_bytes)
        prepared = prepare_study(study, image_size=image_size, num_slices=num_slices)
        payload = _predict_prepared(prepared, file.filename or "upload", explain, notes)
        payload["sequences"] = [key for key in SEQUENCE_KEYS if key in study.series]
        return payload

    @app.post("/api/explain/{study_id}/{label}")
    def explain_label(study_id: str, label: str, sequence: str | None = None) -> dict[str, object]:
        """Grad-CAM for an explicit study/label pair (used by the UI)."""
        if label not in LABELS:
            raise HTTPException(status_code=400, detail=f"unknown label {label}")
        study = load_study(_study_dir(study_id), study_id=study_id)
        prepared = prepare_study(study, image_size=image_size, num_slices=num_slices)
        result = predict_studies(model, [prepared], device=device)
        attention = result["attention"][0]

        finding = FINDING_BY_KEY[label]
        chosen = sequence or next(
            (key for key in finding.sequences if key in study.series), next(iter(study.series))
        )
        if chosen not in study.series:
            raise HTTPException(status_code=400, detail=f"sequence {chosen} not present")

        seq_index = SEQUENCE_KEYS.index(chosen)
        slice_index = int(np.argmax(attention[seq_index]))
        image = torch.from_numpy(prepared.volume.astype(np.float32) / 255.0)[None]
        cam = gradcam(model, image, LABELS.index(label), seq_index, slice_index)
        figure = gradcam_figure(
            _series_from_prepared(prepared)[chosen],
            cam,
            slice_index,
            label,
            title=f"{display_name(label)} · {chosen.replace('_', ' ')} · slice {slice_index}",
        )
        return {
            "study_id": study_id,
            "label": label,
            "sequence": chosen,
            "slice": slice_index,
            "probability": float(result["probabilities"][0][LABELS.index(label)]),
            "png": figure_to_base64(figure),
        }

    return app
