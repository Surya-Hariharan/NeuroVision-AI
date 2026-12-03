"""Sample studies: a few held-out BraTS patients already on this machine, to try the app without files."""

import csv
from functools import lru_cache

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from src.app import config
from src.app.schemas import Sample
from src.lesion import SEQUENCES


router = APIRouter(prefix="/samples", tags=["Sample studies"])


@lru_cache(maxsize=1)
def sample_files():
    """Map each sample ID to its four files. Only these files can ever be served."""
    samples = {}
    if not config.MANIFEST.is_file():
        return samples
    with config.MANIFEST.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["partition"] != "test":
                continue
            files = {sequence: config.SAMPLE_ROOT / row[sequence] for sequence in SEQUENCES}
            if all(path.is_file() for path in files.values()):
                samples[row["patient_id"]] = files
            if len(samples) == config.SAMPLE_LIMIT:
                break
    return samples


@router.get("", response_model=list[Sample])
def list_samples():
    return [{"id": sample_id, "files": {sequence: path.name for sequence, path in files.items()}}
            for sample_id, files in sample_files().items()]


@router.get("/{sample_id}/{sequence}", response_class=FileResponse)
def sample_file(sample_id: str, sequence: str):
    path = sample_files().get(sample_id, {}).get(sequence)
    if path is None:
        raise HTTPException(404, "That sample file is not available.")
    return FileResponse(path, filename=path.name, media_type="application/gzip")
