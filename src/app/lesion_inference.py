"""MRI segmentation and research review endpoints."""

import base64
import gzip
import io
import logging
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

import nibabel as nib
import numpy as np
import torch
from fastapi import APIRouter, File, HTTPException, UploadFile

from src.lesion import (
    PREPROCESSING, SEQUENCES, lesion_gradcam, measurements, original_orientation, predict_mask, prepare_study,
)
from src.models.lesion_segmenter import ARCHITECTURE, RADIMAGENET_SHA256, LesionSegmenter


router = APIRouter(prefix="/lesion", tags=["MRI lesion research"])
checkpoint = Path(os.getenv("LESION_MODEL_PATH", "results/radimagenet_lesion/best.pt"))
inference_lock = Lock()
max_bytes = 40 * 1024 * 1024
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_model(path, modified_ns):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (state.get("radimagenet_sha256") != RADIMAGENET_SHA256 or not state.get("epoch")
            or state.get("architecture") != ARCHITECTURE or state.get("preprocessing") != PREPROCESSING):
        raise ValueError(f"Expected a trained {ARCHITECTURE} checkpoint with {PREPROCESSING}. Retrain with src.training.train_lesion.")
    model = LesionSegmenter()
    model.load_state_dict(state["state_dict"], strict=True)
    return model.to(device).eval(), device, state["epoch"], state.get("et_min_voxels", 0)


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


@router.get("/status")
def lesion_status():
    return {"checkpoint_available": checkpoint.is_file(),
            "held_out_evaluation_available": (checkpoint.parent / "metrics.json").is_file()}


@router.post("/analyze")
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
                nib.spatialimages.HeaderDataError, nib.orientations.OrientationError) as error:
            raise HTTPException(422, f"Invalid MRI study. {error}") from error
        model, device, epoch, et_min_voxels = load_model(checkpoint, checkpoint.stat().st_mtime_ns)
        mask = predict_mask(model, volumes, device, batch_size=8, et_min_voxels=et_min_voxels)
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
        return {"epoch": epoch, "measurements": dimensions,
                "mask_nifti_gzip_base64": encode_overlay(stored_mask, reference),
                "gradcam_nifti_gzip_base64": cam_overlay,
                "gradcam_axial_index": center if cam_overlay else None,
                "held_out_evaluation_available": (checkpoint.parent / "metrics.json").is_file()}
    except HTTPException:
        raise
    except (RuntimeError, ValueError, OSError) as error:
        logger.exception("Lesion analysis failed")
        raise HTTPException(503, "Lesion analysis failed. Review the backend log.") from error
    finally:
        inference_lock.release()
