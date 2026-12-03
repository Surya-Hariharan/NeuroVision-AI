"""History of analyses. Only measurements and input checks are stored, never images."""

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException


ROOT = Path(__file__).resolve().parents[2]
folder = Path(os.getenv("LESION_HISTORY_DIR", ROOT / "results" / "studies"))
router = APIRouter(prefix="/studies", tags=["Analysis history"])
STUDY_ID = re.compile(r"[0-9a-f]{32}")


def study_label(filename):
    """Name a study after its FLAIR file, without the sequence suffix."""
    stem = re.sub(r"\.nii(\.gz)?$", "", Path(filename or "").name, flags=re.IGNORECASE)
    return re.sub(r"[_\-. ]*flair$", "", stem, flags=re.IGNORECASE)[:80] or "Unnamed study"


def save_study(label, result):
    study = {"id": uuid.uuid4().hex, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "label": label, **{key: result[key] for key in
                                ("epoch", "measurements", "input_checks", "plane_disagreement")}}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{study['id']}.json").write_text(json.dumps(study), encoding="utf-8")
    return study["id"]


def study_path(study_id):
    path = folder / f"{study_id}.json"
    if not STUDY_ID.fullmatch(study_id) or not path.is_file():
        raise HTTPException(404, "That analysis is not in the history.")
    return path


@router.get("")
def list_studies():
    studies = []
    for path in folder.glob("*.json") if folder.is_dir() else ():
        try:
            studies.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue  # A damaged record should not hide the others.
    return sorted(studies, key=lambda study: study["created"], reverse=True)


@router.delete("/{study_id}", status_code=204)
def delete_study(study_id: str):
    study_path(study_id).unlink()
