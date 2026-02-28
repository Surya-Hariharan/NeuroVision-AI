"""
Data Models and Schemas
"""
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class PredictInput(BaseModel):
    """Input model for prediction endpoint"""
    filename: str
    imageBase64: str = Field(..., description="Base64 encoded image")
    enableUncertainty: Optional[bool] = False


class Prediction(BaseModel):
    """Prediction model"""
    id: int
    filename: str
    originalImageBase64: str
    result: str
    confidence: float
    gradcamOverlayBase64: Optional[str] = None
    entropy: Optional[float] = None
    standardDeviation: Optional[float] = None
    inferenceTimeMs: Optional[int] = None
    createdAt: Optional[datetime] = None
    
    class Config:
        from_attributes = True


class InsertPrediction(BaseModel):
    """Model for creating a new prediction"""
    filename: str
    originalImageBase64: str
    result: str
    confidence: float
    gradcamOverlayBase64: Optional[str] = None
    entropy: Optional[float] = None
    standardDeviation: Optional[float] = None
    inferenceTimeMs: Optional[int] = None


class PredictionStatistics(BaseModel):
    """Statistics model"""
    totalPredictions: int
    tumorDetected: int
    noTumorDetected: int
    averageConfidence: float
    averageInferenceTime: float
    recentPredictions: list[Prediction]


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    express: str = "healthy"
    mlBackend: str
    modelName: Optional[str] = None
    device: Optional[str] = None
    error: Optional[str] = None


class ErrorResponse(BaseModel):
    """Error response model"""
    message: str
    field: Optional[str] = None
    hint: Optional[str] = None
