"""Analysis history endpoints."""

from fastapi import APIRouter, HTTPException, Query

from src.app import database
from src.app.schemas import Study, StudyChanges, StudyPage


router = APIRouter(prefix="/studies", tags=["Analysis history"])
MISSING = "That analysis is not in the history."


@router.get("", response_model=StudyPage)
def list_studies(search: str = Query("", max_length=80), limit: int = Query(20, ge=1, le=100),
                 offset: int = Query(0, ge=0)):
    total, items = database.find_studies(search.strip(), limit, offset)
    return {"total": total, "items": items}


@router.get("/{study_id}", response_model=Study)
def read_study(study_id: str):
    study = database.get_study(study_id)
    if study is None:
        raise HTTPException(404, MISSING)
    return study


@router.patch("/{study_id}", response_model=Study)
def edit_study(study_id: str, changes: StudyChanges):
    study = database.update_study(study_id, changes.model_dump())
    if study is None:
        raise HTTPException(404, MISSING)
    return study


@router.delete("/{study_id}", status_code=204)
def remove_study(study_id: str):
    if not database.delete_study(study_id):
        raise HTTPException(404, MISSING)
