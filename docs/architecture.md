# NeuroVision AI - System Architecture

## Overview

NeuroVision AI is a production-grade brain tumor classification system built with a modern three-tier architecture. The system leverages deep learning for medical image analysis, providing explainable AI capabilities through Grad-CAM++ visualizations and uncertainty quantification via Monte Carlo dropout.

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         Client Layer                            │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │          React Frontend (TypeScript + Vite)              │   │
│  │  • Modern UI with Tailwind CSS                           │   │
│  │  • File upload with drag-and-drop                        │   │
│  │  • Real-time prediction visualization                    │   │
│  │  • Responsive design                                     │   │
│  └──────────────────────────────────────────────────────────┘   │
└───────────────────────────┬─────────────────────────────────────┘
                            │ HTTP/REST (Port 5173)
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Application Layer                          │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Flask Backend (Python)                      │   │
│  │  • API Gateway & Request Routing                         │   │
│  │  • CORS Configuration                                    │   │
│  │  • Request/Response Validation (Pydantic)                │   │
│  │  • In-memory Storage (MemoryStorage)                     │   │
│  │  • Health & Statistics Endpoints                         │   │
│  └──────────────────────────────────────────────────────────┘   │
└───────────────────────────┬─────────────────────────────────────┘
                            │ HTTP/REST (Port 5000)
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                       ML Inference Layer                        │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │             FastAPI ML Backend (Python)                  │   │
│  │  • ResNet34 Model Inference                              │   │
│  │  • Grad-CAM++ Visualization                              │   │
│  │  • Monte Carlo Dropout (Uncertainty)                     │   │
│  │  • Image Preprocessing Pipeline                          │   │
│  │  • GPU/CPU Inference Optimization                        │   │
│  └──────────────────────────────────────────────────────────┘   │
└───────────────────────────┬─────────────────────────────────────┘
                            │ (Port 8000)
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                         Model Layer                             │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │        Pre-trained ResNet34 (PyTorch)                    │   │
│  │  • Trained on BraTS2021 dataset                          │   │
│  │  • Binary classification (Tumor/No Tumor)                │   │
│  │  • 4-channel input (T1, T1ce, T2, FLAIR)                 │   │
│  │  • Dropout layers for uncertainty                        │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## Technology Stack

### Frontend
- **Framework:** React 18.3.1 with TypeScript
- **Build Tool:** Vite 7.3.0
- **Styling:** Tailwind CSS 4.0.0
- **State Management:** TanStack Query (React Query) v5
- **HTTP Client:** Axios
- **File Upload:** react-dropzone
- **UI Components:** Custom components with Radix UI primitives

### Backend (Flask)
- **Framework:** Flask 3.0
- **Language:** Python 3.8+
- **Validation:** Pydantic V2
- **CORS:** flask-cors
- **Configuration:** python-dotenv
- **HTTP Client:** requests library

### ML Backend (FastAPI)
- **Framework:** FastAPI
- **Deep Learning:** PyTorch 2.0+
- **Computer Vision:** OpenCV, Pillow (PIL)
- **Explainable AI:** Custom Grad-CAM++ implementation
- **Data Processing:** NumPy, pandas
- **API Documentation:** Auto-generated Swagger/OpenAPI

### Infrastructure
- **Containerization:** Docker & Docker Compose
- **Model Format:** PyTorch (.pt, .pth)
- **Data Format:** NumPy arrays (.npy)
- **Configuration:** YAML files

---

## System Components

### 1. Frontend Application (`frontend/`)

**Purpose:** User interface for brain scan upload and result visualization

**Key Features:**
- Drag-and-drop file upload
- Real-time prediction display
- Grad-CAM++ heatmap overlay
- Uncertainty metrics visualization
- Prediction history
- Responsive design for mobile/tablet/desktop

**Technology Details:**
- TypeScript for type safety
- Vite for fast development and optimized builds
- TanStack Query for server state management
- Tailwind CSS for utility-first styling

### 2. Flask Backend (`backend/`)

**Purpose:** API gateway and business logic layer

**Key Responsibilities:**
- Receive and validate client requests
- Forward image data to ML backend
- Store predictions in memory
- Provide health checks and statistics
- Handle CORS for cross-origin requests

**API Endpoints:**
```
GET  /api/health               - Health check
POST /api/predict              - Basic prediction
POST /api/predict/visualization - Prediction with Grad-CAM++
GET  /api/predict/:id          - Get prediction by ID
GET  /api/predictions          - List all predictions
POST /api/predictions          - Create new prediction record
GET  /api/statistics           - System statistics
```

### 3. ML Backend (`src/app/`)

**Purpose:** Core machine learning inference engine

**Key Responsibilities:**
- Load and manage trained models
- Preprocess medical images
- Perform inference with ResNet34
- Generate Grad-CAM++ visualizations
- Calculate uncertainty metrics
- Optimize GPU/CPU utilization

**API Endpoints:**
```
GET  /health                   - ML service health
POST /predict                  - Basic inference
POST /predict/visualize        - Inference + Grad-CAM++
POST /predict/uncertainty      - Inference + uncertainty
```

### 4. Core Modules (`src/`)

**Module Structure:**
```
src/
├── models/          # Neural network architectures
│   ├── resnet_baseline.py     # Standard ResNet34
│   ├── bayesian_resnet.py     # Bayesian ResNet variant
│   └── factory.py             # Model creation factory
├── data/            # Data loading and augmentation
│   ├── dataset.py             # PyTorch Dataset classes
│   ├── transforms.py          # Image transforms
│   └── extract_slices.py      # Data preprocessing
├── training/        # Training pipeline
│   ├── trainer.py             # Training orchestrator
│   ├── losses.py              # Custom loss functions
│   └── evaluate.py            # Evaluation metrics
├── uncertainty/     # Uncertainty quantification
│   └── monte_carlo.py         # MC Dropout implementation
├── evaluation/      # Model interpretation
│   ├── gradcam.py             # Grad-CAM++ implementation
│   └── metrics.py             # Evaluation metrics
└── utils/           # Utilities
    ├── logger.py              # Logging configuration
    └── seed.py                # Reproducibility utils
```

---

## Data Flow

### 1. Upload Flow
```
User → Frontend → Flask Backend → ML Backend → Model
                     ↓
              Validation & Storage
```

**Steps:**
1. User uploads MRI scan (PNG/JPG)
2. Frontend encodes image to Base64
3. Flask backend validates request schema
4. Image forwarded to ML backend
5. ML backend preprocesses image
6. Model performs inference
7. Results returned through chain
8. Frontend displays prediction + heatmap

### 2. Prediction Flow
```
Image → Preprocessing → Model Forward Pass → Post-processing → Response
           ↓                    ↓                  ↓
        Resize           Binary Output      Grad-CAM++ + Uncertainty
        Normalize        (Tumor/No Tumor)   Visualization
        ToTensor
```

### 3. Uncertainty Estimation Flow
```
Input Image → Enable Dropout → Multiple Forward Passes (n=50)
                                        ↓
                              Collect Predictions
                                        ↓
                        ┌───────────────┼───────────────┐
                        ↓               ↓               ↓
                    Mean Pred      Std Deviation    Entropy
                        └───────────────┴───────────────┘
                                        ↓
                              Uncertainty Metrics
```

---

## Model Architecture

### ResNet34 Baseline

**Input:** 4-channel MRI image (224×224×4)
- T1: Spin-lattice relaxation
- T1ce: T1-weighted with contrast enhancement
- T2: Spin-spin relaxation
- FLAIR: Fluid Attenuated Inversion Recovery

**Architecture:**
```
Input (224×224×4)
    ↓
Conv1 (7×7, stride=2) + BatchNorm + ReLU
    ↓
MaxPool (3×3, stride=2)
    ↓
Layer 1: 3× [Conv 3×3] blocks
    ↓
Layer 2: 4× [Conv 3×3] blocks (stride=2)
    ↓
Layer 3: 6× [Conv 3×3] blocks (stride=2)
    ↓
Layer 4: 3× [Conv 3×3] blocks (stride=2)
    ↓
AdaptiveAvgPool (1×1)
    ↓
Dropout (p=0.4)
    ↓
Fully Connected (512 → 1)
    ↓
Sigmoid Activation
    ↓
Output: Probability [0, 1]
```

**Training Details:**
- **Loss Function:** Focal Loss (α=1.0, γ=2.0)
- **Optimizer:** AdamW (lr=0.0001, weight_decay=0.0001)
- **Scheduler:** CosineAnnealingWarmRestarts
- **Batch Size:** 16
- **Epochs:** 30
- **Mixed Precision:** Enabled (AMP)
- **Dataset:** BraTS2021 (Brain Tumor Segmentation Challenge)

---

## Security & Best Practices

### Security Measures
- **Input Validation:** Pydantic schemas for all API requests
- **File Type Validation:** Only PNG/JPG images accepted
- **Size Limits:** Maximum 10MB per upload
- **CORS Configuration:** Explicit origin and header control
- **Environment Variables:** Sensitive config in .env files
- **No Data Persistence:** In-memory storage (cleared on restart)

### Performance Optimizations
- **Mixed Precision Training:** FP16 for faster training
- **Batch Processing:** Efficient data loading with DataLoader
- **Model Caching:** Models loaded once at startup
- **GPU Utilization:** CUDA acceleration when available
- **Frontend Bundling:** Vite for optimized production builds
- **Image Compression:** Client-side compression before upload

### Reliability Features
- **Health Endpoints:** Monitor service availability
- **Error Handling:** Graceful degradation on failures
- **Logging:** Comprehensive logging at all layers
- **Timeout Management:** Request timeouts to prevent hangs
- **Model Versioning:** Explicit model version in checkpoints

---

## Deployment Architecture

### Development Environment
```
localhost:5173  → Frontend (Vite Dev Server)
localhost:5000  → Flask Backend
localhost:8000  → ML Backend (FastAPI/Uvicorn)
```

### Production Deployment (Docker Compose)
```yaml
services:
  frontend:
    build: ./frontend
    ports: 80:80
    
  backend:
    build: ./backend
    ports: 5000:5000
    environment:
      - ML_BACKEND_URL=http://ml-backend:8000
    
  ml-backend:
    build: .
    ports: 8000:8000
    environment:
      - MODEL_PATH=/app/models/model_v1.pt
    volumes:
      - ./models:/app/models
```

### Scaling Considerations
- **Horizontal Scaling:** Multiple ML backend instances with load balancer
- **Model Serving:** TorchServe or TensorFlow Serving for production
- **Caching:** Redis for prediction caching
- **Storage:** S3 or cloud storage for model checkpoints
- **Monitoring:** Prometheus + Grafana for metrics
- **Logging:** ELK stack for centralized logs

---

## Configuration Management

### Environment Variables
```bash
# ML Backend
MODEL_PATH=src/models/model_v1.pt
MODEL_NAME=BaselineResNet34
DEVICE=cuda  # or cpu
HOST=0.0.0.0
PORT=8000

# Flask Backend
ML_BACKEND_URL=http://localhost:8000
FLASK_ENV=production
FLASK_DEBUG=False
```

### Training Configurations (`configs/`)
- `baseline.yaml` - Full training configuration
- `default.yaml` - Default hyperparameters

---

## Data Pipeline

### Training Data Structure

Local source volumes and masks are stored under `data/raw/brats2021/`. The training configs still expect generated arrays in `data/processed_zscore_v1/`. Restore the previous patient assignments from Git history or create a new patient manifest before generating inputs.

### Data Preprocessing Pipeline
The intended pipeline normalizes the nonzero foreground of a 3D FLAIR volume, stacks three neighboring axial slices, and resizes to 224 × 224 for the model. Training applies augmentation. The current standalone extractor has regeneration disabled. The web demo takes a single PNG/JPEG and uses a separate preprocessing path. See the [dataset and orientation notes](../README.md#brats-2021-dataset-and-orientation).

---

## API Documentation

### Request/Response Formats

**Prediction Request:**
```json
{
  "filename": "brain_scan_001.png",
  "imageBase64": "iVBORw0KGgoAAAANSUhEU...",
  "enableUncertainty": true
}
```

**Prediction Response:**
```json
{
  "id": "pred_12345",
  "filename": "brain_scan_001.png",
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

---

## Monitoring & Observability

### Health Checks
- **Frontend:** Vite health check
- **Flask Backend:** `/api/health` endpoint
- **ML Backend:** `/health` endpoint

### Metrics Tracked
- Request latency (p50, p95, p99)
- Inference time
- Model accuracy
- Error rates
- GPU utilization
- Memory usage

### Logging Levels
- **DEBUG:** Development debugging
- **INFO:** General information, successful operations
- **WARNING:** Non-critical issues
- **ERROR:** Errors that need attention
- **CRITICAL:** System failures

---

## Future Enhancements

### Planned Features
1. **Multi-class Classification:** Classify tumor types (glioma, meningioma, etc.)
2. **3D Model Support:** Native 3D CNNs for volumetric analysis
3. **User Authentication:** JWT-based auth system
4. **Database Integration:** PostgreSQL for persistent storage
5. **Report Generation:** PDF reports with findings
6. **Batch Processing:** Upload and analyze multiple scans
7. **Model Versioning:** A/B testing of different models
8. **Federated Learning:** Privacy-preserving distributed training

### Performance Improvements
- Model quantization (INT8) for faster inference
- TensorRT optimization for NVIDIA GPUs
- ONNX export for cross-platform compatibility
- Edge deployment on mobile devices

---

## Contributing

For development guidelines and contribution instructions, see:
- [Backend Documentation](./backend.md)
- [Frontend Documentation](./frontend.md)
- Project README.md

---

## License

This project is licensed under the MIT License. See LICENSE file for details.

---

**Last Updated:** February 28, 2026  
**Version:** 1.0.0
