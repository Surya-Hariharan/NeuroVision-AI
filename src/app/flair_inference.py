"""Read a prepared FLAIR study and score its axial slices with the trained model."""

import base64
import gzip
import io
import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch
from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image

from src.flair import MASK_AREA_MM2, PREPROCESSING, VOLUME_SHAPE, axial_batches, prepare_flair
from src.models.resnet_baseline import BaselineResNet34


router = APIRouter()
MAX_UPLOAD = 15 * 1024**2
MAX_NIFTI = 72 * 1024**2


@lru_cache(maxsize=1)
def load_model():
    path = Path(os.getenv("FLAIR_MODEL_PATH", "results/flair_resnet34/model.pt"))
    if not path.is_file():
        raise HTTPException(status_code=503, detail="The trained FLAIR checkpoint is unavailable.")
    device = torch.device(os.getenv("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["architecture"], checkpoint["preprocessing"], checkpoint["label_area_mm2"]) != (
        "BaselineResNet34", PREPROCESSING, MASK_AREA_MM2,
    ):
        raise ValueError("Checkpoint and volume preprocessing are incompatible.")
    threshold = float(checkpoint["threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid validation threshold in the checkpoint.")
    model = BaselineResNet34(pretrained=False, dropout_p=checkpoint["dropout"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device, memory_format=torch.channels_last).eval(), device, threshold


@router.get("/health/flair")
def flair_health():
    _, device, _ = load_model()
    return {"model_loaded": True, "model_name": "BaselineResNet34", "device": str(device)}


def read_volume(upload: UploadFile):
    if not upload.filename or not upload.filename.lower().endswith(".nii.gz"):
        raise HTTPException(status_code=415, detail="Upload a prepared FLAIR .nii.gz file.")
    data = upload.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="The upload exceeds 15 MiB.")
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            unpacked = stream.read(MAX_NIFTI + 1)
        if len(unpacked) > MAX_NIFTI:
            raise ValueError("The decompressed file exceeds the supported volume size.")
        return prepare_flair(nib.Nifti1Image.from_bytes(unpacked))
    except (ValueError, OSError, EOFError, nib.filebasedimages.ImageFileError, nib.spatialimages.HeaderDataError) as error:
        raise HTTPException(status_code=422, detail=str(error) or "Invalid NIfTI volume.") from error


def preview(slice_pixels):
    pixels = np.uint8(np.clip((slice_pixels.numpy() + 2) / 5, 0, 1) * 255)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@router.post("/predict/volume")
def predict_volume(file: UploadFile = File(...)):
    start = perf_counter()
    model, device, threshold = load_model()
    volume = read_volume(file)
    indices = torch.arange(VOLUME_SHAPE[2], device=device)
    slices = []
    with torch.inference_mode():
        for batch in axial_batches(volume.to(device), indices, batch_size=64):
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                features = model.extract_features(batch.contiguous(memory_format=torch.channels_last))
            slices.append(model.classifier(features.float()).flatten().sigmoid())
        scores = torch.cat(slices).cpu()
    top = scores.argsort(descending=True)[:5].tolist()
    return {
        "threshold": threshold,
        "label_area_mm2": MASK_AREA_MM2,
        "slices_scored": len(scores),
        "slices_above_threshold": int((scores >= threshold).sum()),
        "inference_time_ms": round((perf_counter() - start) * 1000),
        "top_slices": [
            {"slice_index": index, "score": scores[index].item(), "preview_png_base64": preview(volume[index])}
            for index in top
        ],
    }
