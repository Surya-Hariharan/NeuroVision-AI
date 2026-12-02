"""
FastAPI server for brain tumor classification inference

Production-ready REST API for serving predictions.
Completely independent of training code and datasets.

Usage:
    uvicorn src.app.main:app --host 0.0.0.0 --port 8000
    
    or
    
    python -m src.app.main
"""

import os
import sys
from pathlib import Path
from typing import Optional
import io
import numpy as np
from PIL import Image

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import base64
import cv2

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.app.inference import BrainTumorInference
from src.app.flair_inference import router as flair_router
from src.app.lesion_inference import router as lesion_router
from src.evaluation.gradcam import GradCAMpp, apply_colormap, overlay_cam_on_image


# ============================================================================
# Configuration
# ============================================================================

# Model configuration (can be set via environment variables)
MODEL_PATH = os.getenv("MODEL_PATH", "src/models/model_v1.pt")
MODEL_NAME = os.getenv("MODEL_NAME", "BaselineResNet34")
DEVICE = os.getenv("DEVICE", None)  # None = auto-detect

# Server configuration
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))


# ============================================================================
# Pydantic Models
# ============================================================================

class PredictionResponse(BaseModel):
    """Response model for predictions"""
    prediction: str
    confidence: float
    probability: float
    
    class Config:
        schema_extra = {
            "example": {
                "prediction": "Tumor",
                "confidence": 0.89,
                "probability": 0.89
            }
        }


class PredictionWithVisualizationResponse(BaseModel):
    """Response model for predictions with Grad-CAM visualization"""
    prediction: str
    confidence: float
    probability: float
    gradcam_overlay: str  # Base64 encoded image
    uncertainty: Optional[dict] = None
    
    class Config:
        schema_extra = {
            "example": {
                "prediction": "Tumor",
                "confidence": 0.89,
                "probability": 0.89,
                "gradcam_overlay": "data:image/png;base64,iVBORw0KG...",
                "uncertainty": {
                    "entropy": 0.12,
                    "std": 0.05,
                    "rejected": False
                }
            }
        }


class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str
    model_loaded: bool
    model_name: str
    device: str


# ============================================================================
# FastAPI App
# ============================================================================

app = FastAPI(
    title="NeuroVision AI - Brain Tumor Classification API",
    description="Production API for brain tumor detection from MRI images",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)
app.include_router(flair_router)
app.include_router(lesion_router)

# CORS middleware (configure according to your needs)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Update this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global inference model (loaded on startup)
inference_model: Optional[BrainTumorInference] = None


# ============================================================================
# Startup & Shutdown Events
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    global inference_model
    
    print("="*80)
    print("🚀 Starting NeuroVision AI API Server")
    print("="*80)
    
    try:
        # Check if model file exists
        model_path = Path(MODEL_PATH)
        if not model_path.exists():
            print(f"Legacy PNG/JPEG checkpoint unavailable at {MODEL_PATH}.")
            inference_model = None
        else:
            print(f"📦 Loading model from: {MODEL_PATH}")
            inference_model = BrainTumorInference(
                model_path=MODEL_PATH,
                model_name=MODEL_NAME,
                device=DEVICE
            )
            print("✓ Model loaded successfully!")
    
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("Legacy PNG/JPEG inference is unavailable.")
        inference_model = None
    
    print("="*80)
    print(f"📍 Server running at http://{HOST}:{PORT}")
    print(f"📖 API Documentation: http://{HOST}:{PORT}/docs")
    print("="*80)


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    print("\n👋 Shutting down NeuroVision AI API Server")


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", tags=["General"])
async def root():
    """Root endpoint"""
    return {
        "message": "NeuroVision AI - Brain Tumor Classification API",
        "version": "1.0.0",
        "documentation": "/docs",
        "health": "/health/flair",
        "volume_prediction": "/predict/volume",
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """
    Health check endpoint
    
    Returns server status and model information
    """
    return HealthResponse(
        status="healthy",
        model_loaded=inference_model is not None,
        model_name=MODEL_NAME,
        device=str(inference_model.device) if inference_model else "N/A"
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(file: UploadFile = File(...)):
    """
    Predict tumor presence from uploaded MRI image
    
    Args:
        file: Uploaded image file (PNG, JPG, JPEG)
        
    Returns:
        PredictionResponse with prediction, confidence, and probability
        
    Raises:
        HTTPException: If model not loaded or prediction fails
    """
    # Check if model is loaded
    if inference_model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded. Please ensure model exists at {MODEL_PATH}"
        )
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400,
            detail="File must be an image (PNG, JPG, JPEG)"
        )
    
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Make prediction
        label, confidence = inference_model.get_prediction_with_confidence(image)
        probability = inference_model.predict(image, return_probability=True)
        
        # Return response
        return PredictionResponse(
            prediction=label,
            confidence=float(confidence),
            probability=float(probability)
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(files: list[UploadFile] = File(...)):
    """
    Predict tumor presence from multiple uploaded MRI images
    
    Args:
        files: List of uploaded image files
        
    Returns:
        List of predictions
        
    Raises:
        HTTPException: If model not loaded or prediction fails
    """
    # Check if model is loaded
    if inference_model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded. Please ensure model exists at {MODEL_PATH}"
        )
    
    if len(files) > 50:
        raise HTTPException(
            status_code=400,
            detail="Maximum 50 images per batch"
        )
    
    results = []
    
    try:
        for file in files:
            # Validate file type
            if not file.content_type.startswith('image/'):
                results.append({
                    "filename": file.filename,
                    "error": "Not an image file"
                })
                continue
            
            # Read and predict
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert('RGB')
            
            label, confidence = inference_model.get_prediction_with_confidence(image)
            probability = inference_model.predict(image, return_probability=True)
            
            results.append({
                "filename": file.filename,
                "prediction": label,
                "confidence": float(confidence),
                "probability": float(probability)
            })
        
        return {"predictions": results}
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.post("/predict/visualize", response_model=PredictionWithVisualizationResponse, tags=["Prediction"])
async def predict_with_visualization(
    file: UploadFile = File(...),
    use_mc_dropout: bool = False
):
    """
    Predict tumor presence with Grad-CAM++ visualization overlay
    
    Args:
        file: Uploaded image file (PNG, JPG, JPEG)
        use_mc_dropout: Use MC Dropout for uncertainty estimation
        
    Returns:
        PredictionWithVisualizationResponse with prediction, confidence, and Grad-CAM overlay
        
    Raises:
        HTTPException: If model not loaded or prediction fails
    """
    # Check if model is loaded
    if inference_model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded. Please ensure model exists at {MODEL_PATH}"
        )
    
    # Validate file type
    is_npy = file.filename.endswith('.npy')
    if not is_npy and not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400,
            detail="File must be an image (PNG, JPG, JPEG) or numpy array (.npy)"
        )
    
    try:
        # Read file
        contents = await file.read()
        
        if is_npy:
            # Load .npy file directly
            npy_array = np.load(io.BytesIO(contents))
            
            # Handle different shapes: (C, H, W) or (H, W, C)
            if len(npy_array.shape) == 3:
                if npy_array.shape[0] == 3 or npy_array.shape[0] == 1:  # (C, H, W)
                    npy_array = np.transpose(npy_array, (1, 2, 0))  # Convert to (H, W, C)
                
                # Normalize for visualization (original_image)
                npy_min, npy_max = npy_array.min(), npy_array.max()
                if npy_max > npy_min:
                    original_image = ((npy_array - npy_min) / (npy_max - npy_min) * 255).astype(np.uint8)
                else:
                    original_image = np.zeros_like(npy_array, dtype=np.uint8)
                
                # If single channel, convert to RGB
                if original_image.shape[-1] == 1:
                    original_image = np.repeat(original_image, 3, axis=-1)
                elif original_image.shape[-1] == 3:
                    # Take first channel for grayscale brain scan
                    original_image = np.repeat(original_image[:, :, 0:1], 3, axis=-1)
            else:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid .npy shape: {npy_array.shape}. Expected (C, H, W) or (H, W, C)"
                )
            
            # Use the original npy_array for prediction (it's already preprocessed)
            image = npy_array
        else:
            # Load image file
            image = Image.open(io.BytesIO(contents)).convert('RGB')
            original_image = np.array(image)
        
        # Make prediction
        label, confidence = inference_model.get_prediction_with_confidence(image)
        
        # Get uncertainty if requested
        uncertainty_info = None
        if use_mc_dropout:
            uncertainty_result = inference_model.predict(
                image, 
                use_mc_dropout=True, 
                return_uncertainty=True
            )
            probability = uncertainty_result['probability']
            uncertainty_info = {
                'entropy': uncertainty_result['entropy'],
                'std': uncertainty_result['std'],
                'variance': uncertainty_result['variance'],
                'rejected': uncertainty_result['rejected'],
                'mc_samples': uncertainty_result['mc_samples']
            }
        else:
            probability = inference_model.predict(image, return_probability=True)
        
        # Generate Grad-CAM++
        tensor = inference_model.preprocess_image(image).to(inference_model.device)
        
        # Create GradCAM object
        gradcam = GradCAMpp(inference_model.model, target_layer='layer4')
        
        # Generate heatmap
        cam = gradcam.generate_cam(tensor)
        
        # Apply colormap and overlay
        overlay = overlay_cam_on_image(original_image, cam, alpha=0.5)
        
        # Convert overlay to base64
        _, buffer = cv2.imencode('.png', cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        img_data_uri = f"data:image/png;base64,{img_base64}"
        
        # Cleanup
        gradcam.remove()
        
        # Return response
        return PredictionWithVisualizationResponse(
            prediction=label,
            confidence=float(confidence),
            probability=float(probability),
            gradcam_overlay=img_data_uri,
            uncertainty=uncertainty_info
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction with visualization failed: {str(e)}"
        )


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    """
    Run the FastAPI server
    
    Usage:
        python -m src.app.main
    """
    uvicorn.run(
        "src.app.main:app",
        host=HOST,
        port=PORT,
        reload=False,  # Set to True for development
        log_level="info"
    )
