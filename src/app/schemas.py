"""The shape of every API response. frontend/src/features/lesion.ts mirrors these."""

from typing import Annotated, Literal, Optional

from pydantic import BaseModel, StringConstraints


class Extent(BaseModel):
    left_right: float
    anterior_posterior: float
    inferior_superior: float


class Measurement(BaseModel):
    volume_ml: float
    extent_mm: Optional[Extent]


class Measurements(BaseModel):
    whole_tumor: Measurement
    tumor_core: Measurement
    enhancing_tumor: Measurement


class InputCheck(BaseModel):
    check: str
    status: Literal["ok", "warning"]
    detail: str


class Analysis(BaseModel):
    epoch: int
    planes: list[str]
    input_checks: list[InputCheck]
    plane_disagreement: Optional[float]
    measurements: Measurements
    mask_nifti_gzip_base64: str
    gradcam_nifti_gzip_base64: Optional[str]
    gradcam_axial_index: Optional[int]
    held_out_evaluation_available: bool
    study_id: Optional[str]


class ModelStatus(BaseModel):
    checkpoint_available: bool
    held_out_evaluation_available: bool


class ModelInfo(BaseModel):
    architecture: str
    preprocessing: str
    sequences: list[str]
    device: Literal["GPU", "CPU"]
    epoch: Optional[int]
    planes: Optional[list[str]]


class Epoch(BaseModel):
    epoch: int
    train_loss: float
    validation_dice: float
    validation_dice_whole_tumor: float
    validation_dice_tumor_core: float
    validation_dice_enhancing_tumor: float


class RegionScore(BaseModel):
    mean_dice: float
    mean_hd95_mm: Optional[float]
    mean_abs_volume_error_ml: float


class RegionScores(BaseModel):
    whole_tumor: RegionScore
    tumor_core: RegionScore
    enhancing_tumor: RegionScore


class Evaluation(BaseModel):
    selected_epoch: int
    test_patients: int
    test: RegionScores


class Metrics(BaseModel):
    history: list[Epoch]
    evaluation: Optional[Evaluation]


class Study(BaseModel):
    id: str
    created: str
    label: str
    note: str
    epoch: int
    plane_disagreement: Optional[float]
    measurements: Measurements
    input_checks: list[InputCheck]


class StudyPage(BaseModel):
    total: int
    items: list[Study]


class StudyChanges(BaseModel):
    label: Optional[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]] = None
    note: Optional[Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)]] = None


class Sample(BaseModel):
    id: str
    files: dict[str, str]


class Health(BaseModel):
    status: Literal["ok"]
    checkpoint_available: bool
    calibration_available: bool
    studies_stored: int
    samples_available: int
