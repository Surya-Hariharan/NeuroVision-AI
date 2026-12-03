"""MRI segmentation and research review endpoints."""

import base64
import gzip
import io
import json
import logging
import sqlite3
from functools import lru_cache
from threading import Lock

import nibabel as nib
import numpy as np
import torch
from fastapi import APIRouter, File, HTTPException, UploadFile

from src.app import config
from src.app.database import add_study, study_label
from src.app.schemas import Analysis, Metrics, ModelInfo, ModelStatus
from src.data.acquisition import load_calibration
from src.lesion import (
    PREPROCESSING, SEQUENCES, input_checks, lesion_gradcam, measurements, original_orientation, predict_study,
    prepare_study,
)
from src.models.lesion_segmenter import ARCHITECTURE, RADIMAGENET_SHA256, LesionSegmenter


router = APIRouter(prefix="/lesion", tags=["MRI lesion research"])
checkpoint = config.CHECKPOINT
inference_lock = Lock()
max_bytes = config.MAX_UPLOAD_BYTES
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_model(path, modified_ns):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (state.get("radimagenet_sha256") != RADIMAGENET_SHA256 or not state.get("epoch")
            or state.get("architecture") != ARCHITECTURE or state.get("preprocessing") != PREPROCESSING):
        raise ValueError(f"Expected a trained {ARCHITECTURE} checkpoint with {PREPROCESSING}. Retrain in notebook 02.")
    model = LesionSegmenter()
    model.load_state_dict(state["state_dict"], strict=True)
    settings = {"epoch": state["epoch"], "planes": tuple(state["planes"]),
                "et_min_voxels": state.get("et_min_voxels", 0),
                "disagreement_warning": state.get("disagreement_warning")}
    return model.to(device).eval(), device, settings


def read_image(upload):
    if not (upload.filename or "").lower().endswith((".nii", ".nii.gz")):
        raise ValueError("Upload .nii or .nii.gz files.")
    data = upload.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Each volume must be under 40 MiB.")
    if (upload.filename or "").lower().endswith(".gz"):
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as source:
            data = source.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError("Each decompressed volume must be under 40 MiB.")
    return nib.Nifti1Image.from_bytes(data)


def encode_overlay(data, reference):
    image = nib.Nifti1Image(data, reference.affine)
    image.header.set_xyzt_units("mm")
    return base64.b64encode(gzip.compress(image.to_bytes(), compresslevel=2)).decode("ascii")


@router.get("/status", response_model=ModelStatus)
def lesion_status():
    return {"checkpoint_available": checkpoint.is_file(),
            "held_out_evaluation_available": (checkpoint.parent / "metrics.json").is_file()}


@router.get("/model", response_model=ModelInfo)
def lesion_model():
    """What is loaded for analysis. Safe to call before a checkpoint exists."""
    info = {"architecture": ARCHITECTURE, "preprocessing": PREPROCESSING, "sequences": list(SEQUENCES),
            "device": "GPU" if torch.cuda.is_available() else "CPU", "epoch": None, "planes": None}
    if checkpoint.is_file():
        try:
            _, _, settings = load_model(checkpoint, checkpoint.stat().st_mtime_ns)
            info.update(epoch=settings["epoch"], planes=list(settings["planes"]))
        except (RuntimeError, ValueError, OSError, KeyError):
            logger.exception("The checkpoint could not be loaded")
    return info


@router.get("/metrics", response_model=Metrics)
def lesion_metrics():
    """Training history and, after evaluation, held-out results of the loaded run. No patient data."""
    def read(name):
        path = checkpoint.parent / name
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        except (OSError, ValueError):
            return None  # The trainer may be rewriting the file.

    metrics = read("metrics.json")
    return {"history": read("history.json") or [],
            "evaluation": {"selected_epoch": metrics["selected_epoch"], "test": metrics["test"]["regions"],
                           "test_patients": metrics["test"]["patients"]} if metrics else None}


@router.post("/analyze", response_model=Analysis)
def analyze_lesion(
    flair: UploadFile = File(...),
    t1: UploadFile = File(...),
    t1ce: UploadFile = File(...),
    t2: UploadFile = File(...),
):
    if not checkpoint.is_file():
        raise HTTPException(503, "A trained lesion checkpoint is unavailable.")
    if not inference_lock.acquire(blocking=False):
        raise HTTPException(429, "Another MRI study is being analyzed. Try again shortly.")
    try:
        try:
            images = dict(zip(SEQUENCES, map(read_image, (flair, t1, t1ce, t2))))
            volumes, _ = prepare_study(images)
        except (ValueError, OSError, EOFError, np.linalg.LinAlgError, nib.filebasedimages.ImageFileError,
                nib.spatialimages.HeaderDataError, nib.orientations.OrientationError,
                nib.wrapstruct.WrapStructError) as error:
            raise HTTPException(422, f"Invalid MRI study. {error}") from error
        model, device, settings = load_model(checkpoint, checkpoint.stat().st_mtime_ns)
        checks, _ = input_checks(volumes, load_calibration())
        mask, details = predict_study(model, volumes, device, settings["planes"], 16, settings["et_min_voxels"])
        disagreement = details["plane_disagreement"]
        if disagreement is not None and settings["disagreement_warning"] is not None:
            high = disagreement > settings["disagreement_warning"]
            checks.append({"check": "plane_agreement", "status": "warning" if high else "ok",
                           "detail": f"Whole-tumor masks from the three viewing planes differ by {disagreement:.1%}."
                           + (" Higher than 95% of validation studies; review the mask carefully." if high else "")})
        reference = images["flair"]
        stored_mask = original_orientation(mask, reference).copy()
        dimensions = measurements(stored_mask, reference.affine)
        stored_mask[stored_mask == 3] = 4
        center = int((mask > 0).sum(axis=(1, 2)).argmax())
        cam = lesion_gradcam(model, volumes, mask, center, device)
        cam_overlay = None
        if cam is not None:
            heatmap = np.zeros(mask.shape, dtype=np.uint8)
            heatmap[center] = np.rint(cam * 255).astype(np.uint8)
            cam_overlay = encode_overlay(original_orientation(heatmap, reference).copy(), reference)
        result = {"epoch": settings["epoch"], "planes": list(settings["planes"]),
                "input_checks": checks, "plane_disagreement": disagreement, "measurements": dimensions,
                "mask_nifti_gzip_base64": encode_overlay(stored_mask, reference),
                "gradcam_nifti_gzip_base64": cam_overlay,
                "gradcam_axial_index": center if cam_overlay else None,
                "held_out_evaluation_available": (checkpoint.parent / "metrics.json").is_file()}
        try:
            result["study_id"] = add_study(study_label(flair.filename), result)
        except (OSError, sqlite3.Error):
            logger.exception("The analysis could not be added to the history")
            result["study_id"] = None
        return result
    except HTTPException:
        raise
    except (RuntimeError, ValueError, OSError) as error:
        logger.exception("Lesion analysis failed")
        raise HTTPException(503, "Lesion analysis failed. Review the backend log.") from error
    finally:
        inference_lock.release()
