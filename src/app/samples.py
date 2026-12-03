"""Sample studies: a few held-out BraTS patients already on this machine, to try the app without files."""

import csv
import os
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from src.lesion import SEQUENCES


ROOT = Path(__file__).resolve().parents[2]
manifest = ROOT / "artifacts" / "dataset_split" / "patients.csv"
data_root = Path(os.getenv("LESION_SAMPLE_ROOT", ROOT / "data" / "raw" / "brats2021"))
router = APIRouter(prefix="/samples", tags=["Sample studies"])
LIMIT = 4


@lru_cache(maxsize=1)
def sample_files():
    """Map each sample ID to its four files. Only these files can ever be served."""
    samples = {}
    if not manifest.is_file():
        return samples
    with manifest.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["partition"] != "test":
                continue
            files = {sequence: data_root / row[sequence] for sequence in SEQUENCES}
            if all(path.is_file() for path in files.values()):
                samples[row["patient_id"]] = files
            if len(samples) == LIMIT:
                break
    return samples


@router.get("")
def list_samples():
    return [{"id": sample_id, "files": {sequence: path.name for sequence, path in files.items()}}
            for sample_id, files in sample_files().items()]


@router.get("/{sample_id}/{sequence}")
def sample_file(sample_id: str, sequence: str):
    path = sample_files().get(sample_id, {}).get(sequence)
    if path is None:
        raise HTTPException(404, "That sample file is not available.")
    return FileResponse(path, filename=path.name, media_type="application/gzip")
