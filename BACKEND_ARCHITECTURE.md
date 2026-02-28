# NeuroVision AI - Backend Architecture

## 📋 Overview

The NeuroVision AI backend follows a **modular, layered architecture** with clear separation of concerns:

```
┌─────────────────────────────────────────────────────────┐
│                      Frontend (React)                    │
└────────────────────┬────────────────────────────────────┘
                     │ HTTP/REST
┌────────────────────▼────────────────────────────────────┐
│              Express.js Backend (Node.js)               │
│  - API Routes & Validation                              │
│  - Database Management (PostgreSQL/Drizzle ORM)         │
│  - Business Logic & CRUD Operations                     │
│  - Request/Response Transformation                      │
└────────────────────┬────────────────────────────────────┘
                     │ HTTP/REST
┌────────────────────▼────────────────────────────────────┐
│            FastAPI Backend (Python)                     │
│  - ML Model Inference (PyTorch)                         │
│  - Grad-CAM++ Visualization                             │
│  - Uncertainty Quantification                           │
│  - Image Preprocessing                                  │
└─────────────────────────────────────────────────────────┘
```

---

## 🏗️ Architecture Components

### 1. **Express.js Backend (Port 5000)**
**Location:** `frontend/server/`

**Responsibilities:**
- RESTful API endpoints
- Database operations (CRUD)
- Request validation (Zod)
- Prediction history management
- Error handling & logging
- ML backend proxy

**Key Files:**
- `index.ts` - Server initialization
- `routes.ts` - API route definitions
- `storage.ts` - Database layer (Drizzle ORM)
- `config.ts` - Environment configuration
- `services/ml-inference.service.ts` - ML backend client
- `middleware/error.middleware.ts` - Error handling

### 2. **FastAPI Backend (Port 8000)**
**Location:** `src/app/`

**Responsibilities:**
- Deep learning inference
- Model loading & management
- Grad-CAM++ generation
- MC Dropout uncertainty estimation
- Image preprocessing & normalization

**Key Files:**
- `main.py` - FastAPI application
- `inference.py` - Inference engine
- `../models/` - Model architectures
- `../evaluation/gradcam.py` - Visualization

---

## 🔌 API Endpoints

### Express.js API (http://localhost:5000/api)

#### **Health Check**
```http
GET /api/health
```
Response:
```json
{
  "status": "ok",
  "express": "healthy",
  "mlBackend": "healthy",
  "modelName": "BaselineResNet34",
  "device": "cuda"
}
```

#### **Prediction with Visualization**
```http
POST /api/predict/visualization
Content-Type: application/json

{
  "filename": "scan.jpg",
  "imageBase64": "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
  "enableUncertainty": true
}
```
Response:
```json
{
  "id": 1,
  "filename": "scan.jpg",
  "result": "TUMOR DETECTED",
  "confidence": 0.945,
  "gradcamOverlayBase64": "data:image/png;base64,iVBORw0K...",
  "entropy": 0.12,
  "standardDeviation": 0.05,
  "inferenceTimeMs": 2450,
  "createdAt": "2026-02-28T10:30:00.000Z"
}
```

#### **Get Prediction History**
```http
GET /api/predictions
```

#### **Get Single Prediction**
```http
GET /api/predictions/:id
```

#### **Delete Prediction**
```http
DELETE /api/predictions/:id
```

#### **Get Statistics**
```http
GET /api/statistics
```
Response:
```json
{
  "totalPredictions": 45,
  "tumorDetected": 23,
  "noTumorDetected": 22,
  "averageConfidence": 0.89,
  "averageInferenceTime": 2341,
  "recentPredictions": [...]
}
```

---

## 🚀 Setup & Installation

### Prerequisites
- **Node.js** 18+ and npm
- **Python** 3.10+
- **PostgreSQL** (optional, defaults to in-memory for dev)
- **CUDA** (optional, for GPU acceleration)

### 1. Express Backend Setup

```bash
cd frontend

# Install dependencies
npm install

# Create environment file
cp .env.example .env

# Edit .env with your configuration
nano .env

# Run database migrations (if using PostgreSQL)
npm run db:push

# Start development server
npm run dev
```

### 2. Python FastAPI Setup

```bash
# From project root
cd ../

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set model path (if not using default)
export MODEL_PATH="results/checkpoints/notebook_training/best_model.pth"

# Start FastAPI server
python -m src.app.main
```

---

## 🔧 Configuration

### Express Backend (.env)

```bash
# Server
PORT=5000
NODE_ENV=development

# ML Backend
ML_BACKEND_URL=http://localhost:8000
ML_BACKEND_TIMEOUT=60000

# Database (optional)
DATABASE_URL=postgresql://user:password@localhost:5432/neurovision

# Request Limits
REQUEST_SIZE_LIMIT=50mb

# CORS
CORS_ORIGIN=*

# Logging
LOG_LEVEL=info
```

### Python Backend (Environment Variables)

```bash
# Model Configuration
MODEL_PATH=results/checkpoints/notebook_training/best_model.pth
MODEL_NAME=BaselineResNet34
DEVICE=cuda  # or cpu

# Server
HOST=0.0.0.0
PORT=8000

# MC Dropout
MC_DROPOUT_SAMPLES=20
UNCERTAINTY_THRESHOLD=0.45
```

---

## 📊 Database Schema

```typescript
// Predictions Table
{
  id: number (primary key, auto-increment)
  filename: string
  originalImageBase64: string (base64 encoded image)
  result: string ("TUMOR DETECTED" | "NO TUMOR DETECTED")
  confidence: number (0-1)
  gradcamOverlayBase64: string | null (base64 encoded overlay)
  entropy: number | null
  standardDeviation: number | null
  inferenceTimeMs: number | null
  createdAt: timestamp (auto-generated)
}
```

---

## 🔒 Security Considerations

1. **Input Validation**: All inputs validated with Zod schemas
2. **File Size Limits**: Max 50MB uploads
3. **CORS**: Configurable origin restrictions
4. **Rate Limiting**: TODO - Add rate limiting middleware
5. **Authentication**: TODO - Add JWT authentication
6. **SQL Injection**: Protected by Drizzle ORM parameterized queries

---

## 🧪 Testing

```bash
# Test Express backend health
curl http://localhost:5000/api/health

# Test Python backend health
curl http://localhost:8000/health

# Test prediction (requires running both backends)
curl -X POST http://localhost:5000/api/predict/visualization \
  -H "Content-Type: application/json" \
  -d '{
    "filename": "test.jpg",
    "imageBase64": "data:image/jpeg;base64,...",
    "enableUncertainty": true
  }'
```

---

## 🐛 Troubleshooting

### ML Backend Connection Error
**Error**: "Cannot connect to ML backend"

**Solution**:
1. Ensure Python FastAPI is running: `python -m src.app.main`
2. Check ML_BACKEND_URL in `.env`
3. Verify port 8000 is not blocked

### Model Not Loaded Error
**Error**: "Model not loaded"

**Solution**:
1. Verify model path exists: `MODEL_PATH=results/checkpoints/notebook_training/best_model.pth`
2. Ensure model file has correct permissions
3. Check FastAPI logs for loading errors

### Database Connection Error
**Error**: "Database connection failed"

**Solution**:
1. Verify PostgreSQL is running
2. Check DATABASE_URL format: `postgresql://user:password@host:port/database`
3. Ensure database exists and user has permissions

---

## 📈 Performance Optimization

1. **Caching**: Implement Redis for frequently accessed predictions
2. **Connection Pooling**: Configure PostgreSQL connection pool
3. **Batch Processing**: Use batch prediction endpoint for multiple images
4. **Model Optimization**: Consider ONNX/TensorRT for faster inference
5. **CDN**: Serve Grad-CAM overlays from CDN in production

---

## 🚀 Production Deployment

### Docker Deployment (Recommended)

```bash
# Build and start all services
docker-compose up -d

# View logs
docker-compose logs -f
```

### Manual Deployment

1. **Express Backend**:
   ```bash
   npm run build
   npm run start
   ```

2. **Python Backend**:
   ```bash
   uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --workers 4
   ```

3. **Environment Variables**: Set all production configs
4. **Database**: Use PostgreSQL (not in-memory)
5. **Reverse Proxy**: Use Nginx for SSL termination
6. **Monitoring**: Set up logging and monitoring (e.g., Prometheus)

---

## 📝 Development Workflow

1. **Start Python backend**: `python -m src.app.main`
2. **Start Express backend**: `cd frontend && npm run dev`
3. **Open browser**: `http://localhost:5000`
4. **Make changes**: Hot-reload enabled for both
5. **Test endpoints**: Use Postman or curl
6. **Check logs**: Monitor console output

---

## 🤝 Contributing

1. Follow REST API design principles
2. Add input validation for all endpoints
3. Write comprehensive error messages
4. Update API documentation
5. Add unit tests for new features
6. Follow TypeScript/Python best practices

---

## 📚 Tech Stack

- **Frontend Framework**: React 18 + TypeScript
- **Backend Framework**: Express.js 5
- **ML Framework**: PyTorch 2.0
- **REST API**: FastAPI 0.109+
- **Database**: PostgreSQL + Drizzle ORM
- **Validation**: Zod (TypeScript), Pydantic (Python)
- **HTTP Client**: Axios
- **State Management**: TanStack Query (React Query)

---

## 📄 License

MIT License - See LICENSE file for details
