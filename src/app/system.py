"""Server health."""

from fastapi import APIRouter

from src.app import database, lesion_inference
from src.app.samples import sample_files
from src.app.schemas import Health
from src.data.acquisition import CALIBRATION_PATH


router = APIRouter(tags=["System"])


@router.get("/health", response_model=Health)
def health():
    return {"status": "ok", "checkpoint_available": lesion_inference.checkpoint.is_file(),
            "calibration_available": CALIBRATION_PATH.is_file(), "studies_stored": database.count_studies(),
            "samples_available": len(sample_files())}
