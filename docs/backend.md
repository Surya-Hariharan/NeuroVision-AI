# NeuroVision AI - Backend Documentation

## Overview

The NeuroVision AI backend consists of two Python-based services:
1. **Flask Backend** - API Gateway and business logic
2. **ML Backend (FastAPI)** - Machine learning inference engine

This document covers setup, API endpoints, development guidelines, and deployment instructions.

---

## Table of Contents

1. [Architecture](#architecture)
2. [Flask Backend](#flask-backend)
3. [ML Backend (FastAPI)](#ml-backend-fastapi)
4. [Setup & Installation](#setup--installation)
5. [API Reference](#api-reference)
6. [Development](#development)
7. [Testing](#testing)
8. [Deployment](#deployment)

---

## Architecture

### System Overview

```
Frontend (React) → Flask Backend → ML Backend (FastAPI) → Model
                       ↓
                  MemoryStorage
```

### Responsibilities

**Flask Backend (`backend/`):**
- API gateway for frontend requests
- Request validation with Pydantic
- CORS configuration
- In-memory storage for predictions
- Health checks and statistics

**ML Backend (`src/app/`):**
- Model loading and management
- Image preprocessing
- Inference execution
- Grad-CAM++ visualization
- Uncertainty quantification

---

## Flask Backend

### Directory Structure

```
backend/
├── app.py              # Main Flask application
├── config.py           # Configuration management
├── models.py           # Pydantic models
├── storage.py          # In-memory storage
├── ml_service.py       # ML backend client
└── requirements.txt    # Python dependencies
```

### Core Components

#### 1. **app.py** - Main Application

```python
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy", "service": "flask-backend"})
```

**Key Features:**
- Flask application initialization
- CORS configuration for cross-origin requests
- Route definitions for all API endpoints
- Error handling and exception management
- Request/response logging

#### 2. **config.py** - Configuration

```python
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    ML_BACKEND_URL = os.getenv('ML_BACKEND_URL', 'http://localhost:8000')
    FLASK_ENV = os.getenv('FLASK_ENV', 'development')
    DEBUG = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'

config = Config()
```

**Configuration Sources:**
- Environment variables (.env file)
- Default values for development
- Production overrides via deployment config

#### 3. **models.py** - Pydantic Schemas

```python
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime

class PredictInput(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255)
    imageBase64: str = Field(..., min_length=1)
    enableUncertainty: bool = Field(default=False)

class PredictionResponse(BaseModel):
    id: str
    filename: str
    prediction: int
    probability: float
    label: str
    confidence: str
    gradcam_image: Optional[str] = None
    original_image: Optional[str] = None
    uncertainty: Optional[dict] = None
    timestamp: datetime
```

**Schema Validation:**
- Automatic type checking
- Field validation (length, range, format)
- Default values
- Optional fields
- Custom validators

#### 4. **storage.py** - In-Memory Storage

```python
from typing import Dict, List
from datetime import datetime

class MemoryStorage:
    def __init__(self):
        self._predictions: Dict[str, dict] = {}
    
    def save_prediction(self, prediction: dict) -> str:
        pred_id = f"pred_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        self._predictions[pred_id] = prediction
        return pred_id
    
    def get_prediction(self, pred_id: str) -> dict:
        return self._predictions.get(pred_id)
    
    def list_predictions(self) -> List[dict]:
        return list(self._predictions.values())

storage = MemoryStorage()
```

**Storage Features:**
- Fast in-memory operations
- Automatic ID generation
- Query by ID
- List all predictions
- Statistics calculation

#### 5. **ml_service.py** - ML Backend Client

```python
import requests
from io import BytesIO
from PIL import Image

class MLInferenceService:
    def __init__(self, base_url: str):
        self.base_url = base_url
    
    def predict(self, image_base64: str, enable_uncertainty: bool):
        # Decode base64 image
        image_data = base64.b64decode(image_base64)
        image_buffer = BytesIO(image_data)
        image_buffer.seek(0)  # Reset buffer position
        
        # Send to ML backend
        files = {'file': ('image.png', image_buffer, 'image/png')}
        data = {'enable_uncertainty': enable_uncertainty}
        
        response = requests.post(
            f'{self.base_url}/predict/visualize',
            files=files,
            data=data
        )
        
        return response.json()

ml_service = MLInferenceService(config.ML_BACKEND_URL)
```

---

## ML Backend (FastAPI)

### Directory Structure

```
src/app/
├── main.py              # FastAPI application
├── inference.py         # Inference class
└── __init__.py
```

### Core Components

#### 1. **main.py** - FastAPI Application

```python
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

app = FastAPI(title="NeuroVision AI - ML Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "ml-backend"}

@app.post("/predict/visualize")
async def predict_visualize(file: UploadFile = File(...)):
    # Load image
    image = Image.open(file.file)
    
    # Run inference
    result = inference_engine.predict(image)
    
    return result
```

**Key Features:**
- Async request handling
- File upload processing
- CORS middleware
- Auto-generated OpenAPI docs
- Model loading at startup

#### 2. **inference.py** - Inference Engine

```python
import torch
from torchvision import transforms
from src.models import create_model
from src.evaluation.gradcam import GradCAMpp

class BrainTumorInference:
    def __init__(self, model_path: str, device: str = None):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._load_model(model_path)
        self.gradcam = GradCAMpp(self.model, self.model.resnet.layer4[-1])
        self.transform = self._get_transforms()
    
    def predict(self, image):
        # Preprocess
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            output = self.model(input_tensor)
            probability = torch.sigmoid(output).item()
        
        # Grad-CAM
        cam = self.gradcam.generate_cam(input_tensor)
        
        return {
            'prediction': 1 if probability >= 0.5 else 0,
            'probability': probability,
            'gradcam': cam
        }
```

---

## Setup & Installation

### Prerequisites

- Python 3.8 or higher
- pip or conda
- CUDA (optional, for GPU support)

### Installation Steps

#### 1. Clone Repository

```bash
git clone https://github.com/Surya-Hariharan/NeuroVision-AI.git
cd "Neurovision AI"
```

#### 2. Create Virtual Environment

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n neurovision python=3.8
conda activate neurovision
```

#### 3. Install Dependencies

**Flask Backend:**
```bash
cd backend
pip install -r requirements.txt
```

**ML Backend:**
```bash
cd ..
pip install -r requirements.txt
```

#### 4. Configure Environment

Create `.env` file in project root:

```env
# ML Backend Configuration
MODEL_PATH=src/models/model_v1.pt
MODEL_NAME=BaselineResNet34
DEVICE=cuda  # or cpu
ML_HOST=0.0.0.0
ML_PORT=8000

# Flask Backend Configuration
ML_BACKEND_URL=http://localhost:8000
FLASK_ENV=development
FLASK_DEBUG=True
FLASK_HOST=0.0.0.0
FLASK_PORT=5000
```

#### 5. Download Pre-trained Model

```bash
# Place your trained model at:
# src/models/model_v1.pt
```

---

## API Reference

### Flask Backend API

Base URL: `http://localhost:5000`

#### 1. Health Check

```http
GET /api/health
```

**Response:**
```json
{
  "status": "healthy",
  "service": "flask-backend",
  "timestamp": "2026-02-28T14:30:00Z",
  "ml_backend_status": "connected"
}
```

#### 2. Prediction with Visualization

```http
POST /api/predict/visualization
Content-Type: application/json
```

**Request Body:**
```json
{
  "filename": "brain_scan.png",
  "imageBase64": "iVBORw0KGgoAAAANSUhEU...",
  "enableUncertainty": true
}
```

**Response:**
```json
{
  "id": "pred_20260228143000",
  "filename": "brain_scan.png",
  "prediction": 1,
  "probability": 0.8765,
  "label": "Tumor Present",
  "confidence": "HIGH",
  "gradcam_image": "data:image/png;base64,...",
  "original_image": "data:image/png;base64,...",
  "uncertainty": {
    "entropy": 0.2341,
    "std_deviation": 0.0456
  },
  "timestamp": "2026-02-28T14:30:00Z"
}
```

#### 3. Get Prediction by ID

```http
GET /api/predict/:id
```

**Response:**
```json
{
  "id": "pred_20260228143000",
  "filename": "brain_scan.png",
  "prediction": 1,
  "probability": 0.8765,
  "timestamp": "2026-02-28T14:30:00Z"
}
```

#### 4. List All Predictions

```http
GET /api/predictions
```

**Response:**
```json
{
  "predictions": [
    {
      "id": "pred_20260228143000",
      "filename": "brain_scan.png",
      "prediction": 1,
      "probability": 0.8765
    }
  ],
  "total": 1
}
```

#### 5. Create Prediction Record

```http
POST /api/predictions
Content-Type: application/json
```

**Request Body:**
```json
{
  "filename": "scan.png",
  "prediction": 1,
  "probability": 0.87
}
```

#### 6. System Statistics

```http
GET /api/statistics
```

**Response:**
```json
{
  "total_predictions": 150,
  "positive_predictions": 67,
  "negative_predictions": 83,
  "average_probability": 0.6234,
  "positive_rate": 0.4467
}
```

### ML Backend API

Base URL: `http://localhost:8000`

#### 1. Health Check

```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "service": "ml-backend",
  "model": "BaselineResNet34",
  "device": "cuda",
  "gpu_available": true
}
```

#### 2. Basic Prediction

```http
POST /predict
Content-Type: multipart/form-data
```

**Form Data:**
- `file`: Image file (PNG/JPG)

**Response:**
```json
{
  "prediction": 1,
  "probability": 0.8765,
  "label": "Tumor Present"
}
```

#### 3. Prediction with Visualization

```http
POST /predict/visualize
Content-Type: multipart/form-data
```

**Form Data:**
- `file`: Image file
- `enable_uncertainty`: boolean (optional)

**Response:**
```json
{
  "prediction": 1,
  "probability": 0.8765,
  "label": "Tumor Present",
  "confidence": "HIGH",
  "gradcam_base64": "iVBORw0KGgo...",
  "original_base64": "iVBORw0KGgo...",
  "uncertainty": {
    "entropy": 0.2341,
    "std_deviation": 0.0456
  }
}
```

#### 4. OpenAPI Documentation

```http
GET /docs
```

Access interactive Swagger UI documentation.

---

## Development

### Running Development Servers

#### Terminal 1: ML Backend

```bash
# Option 1: Using Python
python -m src.app.main

# Option 2: Using Uvicorn
uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --reload
```

#### Terminal 2: Flask Backend

```bash
cd backend
python app.py

# Or with Flask CLI
export FLASK_APP=app.py
flask run --host=0.0.0.0 --port=5000
```

### Code Style

**PEP 8 Compliance:**
```bash
# Format code
black backend/ src/

# Lint code
flake8 backend/ src/

# Type checking
mypy backend/ src/
```

### Adding New Endpoints

**Flask Backend Example:**

```python
@app.route('/api/custom-endpoint', methods=['POST'])
def custom_endpoint():
    try:
        # Validate input
        data = request.get_json()
        input_model = CustomInput(**data)
        
        # Process request
        result = process_custom_request(input_model)
        
        # Return response
        return jsonify(result.model_dump()), 200
        
    except ValidationError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": "Internal server error"}), 500
```

**ML Backend Example:**

```python
@app.post("/custom-inference")
async def custom_inference(file: UploadFile = File(...)):
    try:
        image = await load_image(file)
        result = custom_model.predict(image)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

---

## Testing

### Unit Tests

```bash
# Install pytest
pip install pytest pytest-cov

# Run tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=backend --cov=src
```

### API Testing

**Using cURL:**

```bash
# Health check
curl http://localhost:5000/api/health

# Prediction
curl -X POST http://localhost:5000/api/predict/visualization \
  -H "Content-Type: application/json" \
  -d '{
    "filename": "test.png",
    "imageBase64": "iVBORw0KGgo...",
    "enableUncertainty": true
  }'
```

**Using Python requests:**

```python
import requests
import base64

# Read image
with open('test_image.png', 'rb') as f:
    image_b64 = base64.b64encode(f.read()).decode()

# Make request
response = requests.post(
    'http://localhost:5000/api/predict/visualization',
    json={
        'filename': 'test.png',
        'imageBase64': image_b64,
        'enableUncertainty': True
    }
)

print(response.json())
```

---

## Deployment

### Docker Deployment

#### Build Images

```bash
# Build ML Backend
docker build -t neurovision-ml-backend .

# Build Flask Backend
docker build -t neurovision-flask-backend ./backend
```

#### Run with Docker Compose

```yaml
version: '3.8'

services:
  ml-backend:
    image: neurovision-ml-backend
    ports:
      - "8000:8000"
    environment:
      - MODEL_PATH=/app/models/model_v1.pt
      - DEVICE=cuda
    volumes:
      - ./models:/app/models
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
  
  flask-backend:
    image: neurovision-flask-backend
    ports:
      - "5000:5000"
    environment:
      - ML_BACKEND_URL=http://ml-backend:8000
      - FLASK_ENV=production
    depends_on:
      - ml-backend
```

```bash
docker-compose up -d
```

### Production Deployment

#### Using Gunicorn (Flask)

```bash
pip install gunicorn

gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

#### Using Uvicorn (FastAPI)

```bash
uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Environment Variables

**Production `.env`:**

```env
# Flask Backend
ML_BACKEND_URL=http://ml-backend:8000
FLASK_ENV=production
FLASK_DEBUG=False
LOG_LEVEL=INFO

# ML Backend
MODEL_PATH=/app/models/model_v1.pt
DEVICE=cuda
NUM_WORKERS=4
BATCH_SIZE=8
```

---

## Troubleshooting

### Common Issues

#### 1. CORS Errors

**Problem:** Frontend can't connect to backend

**Solution:** Check CORS configuration in `app.py`:
```python
CORS(app, resources={r"/api/*": {"origins": "*"}})
```

#### 2. ML Backend Connection Failed

**Problem:** Flask can't reach ML backend

**Solution:** Verify ML_BACKEND_URL and ensure ML backend is running:
```bash
curl http://localhost:8000/health
```

#### 3. Model Loading Error

**Problem:** Model file not found

**Solution:** Check MODEL_PATH environment variable and file existence:
```bash
ls -la src/models/model_v1.pt
```

#### 4. GPU Out of Memory

**Problem:** CUDA out of memory error

**Solution:** Reduce batch size or use CPU:
```env
DEVICE=cpu
```

---

## Performance Optimization

### Caching Strategies

```python
from functools import lru_cache

@lru_cache(maxsize=100)
def get_model():
    return load_model(MODEL_PATH)
```

### Async Processing

```python
import asyncio

async def batch_predictions(images):
    tasks = [predict(img) for img in images]
    return await asyncio.gather(*tasks)
```

### Model Optimization

- **Quantization:** Convert to INT8 for faster inference
- **ONNX Export:** Cross-platform compatibility
- **TensorRT:** NVIDIA GPU optimization

---

## Monitoring & Logging

### Structured Logging

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

@app.route('/api/predict', methods=['POST'])
def predict():
    logger.info("Prediction request received", extra={
        "filename": request.json.get('filename'),
        "timestamp": datetime.now().isoformat()
    })
```

### Health Monitoring

```python
@app.route('/api/health')
def health():
    ml_status = check_ml_backend()
    return jsonify({
        "status": "healthy" if ml_status else "degraded",
        "ml_backend": ml_status,
        "timestamp": datetime.now().isoformat()
    })
```

---

## Contributing

### Pull Request Process

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Write/update tests
5. Update documentation
6. Submit pull request

### Code Review Checklist

- [ ] Code follows PEP 8
- [ ] Tests pass
- [ ] Documentation updated
- [ ] No security vulnerabilities
- [ ] Performance acceptable

---

## Support

For issues and questions:
- GitHub Issues: [NeuroVision-AI/issues](https://github.com/Surya-Hariharan/NeuroVision-AI/issues)
- Email: support@neurovision-ai.com

---

**Last Updated:** February 28, 2026  
**Version:** 1.0.0
