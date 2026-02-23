# NeuroVision AI - Deployment Guide

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Docker (optional, for containerized deployment)
- Trained model file (`.pt` or `.pth`)

### Local Development

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Place your trained model:**
   - Copy your trained model to `src/models/model_v1.pt`
   - Or set `MODEL_PATH` environment variable

3. **Run the API server:**
   ```bash
   # Option 1: Using Python directly
   python -m src.app.main
   
   # Option 2: Using uvicorn
   uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

4. **Access the API:**
   - API: http://localhost:8000
   - Docs: http://localhost:8000/docs
   - Health: http://localhost:8000/health

---

## 🐳 Docker Deployment

### Build and Run

```bash
# Build the image
docker build -t neurovision-ai:latest .

# Run the container
docker run -d \
  -p 8000:8000 \
  -v $(pwd)/src/models:/app/src/models:ro \
  -e MODEL_PATH=src/models/model_v1.pt \
  -e MODEL_NAME=BaselineResNet34 \
  --name neurovision-api \
  neurovision-ai:latest
```

### Using Docker Compose

```bash
# Start the service
docker-compose up -d

# View logs
docker-compose logs -f api

# Stop the service
docker-compose down
```

---

## 📡 API Usage

### Health Check

```bash
curl http://localhost:8000/health
```

### Single Prediction

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@path/to/brain_mri.jpg"
```

**Response:**
```json
{
  "prediction": "Tumor",
  "confidence": 0.89,
  "probability": 0.89
}
```

### Batch Prediction

```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg" \
  -F "files=@image3.jpg"
```

---

## 🔧 Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `src/models/model_v1.pt` | Path to trained model |
| `MODEL_NAME` | `BaselineResNet34` | Model architecture |
| `DEVICE` | Auto-detect | `cuda` or `cpu` |
| `HOST` | `0.0.0.0` | Server host |
| `PORT` | `8000` | Server port |

### Example

```bash
export MODEL_PATH="src/models/my_model.pt"
export MODEL_NAME="TumorNet34Bayes"
export DEVICE="cuda"

python -m src.app.main
```

---

## 🧪 Testing

### Test the API

```bash
# Install test dependencies
pip install pytest httpx

# Run tests (if test suite exists)
pytest tests/

# Manual test with curl
curl -X POST "http://localhost:8000/predict" \
  -F "file=@test_image.jpg"
```

---

## 📦 Production Deployment

### Recommended Setup

1. **Use a reverse proxy (nginx)**
2. **Enable HTTPS**
3. **Set up monitoring and logging**
4. **Configure CORS appropriately**
5. **Use environment-specific configurations**

### Example nginx configuration

```nginx
server {
    listen 80;
    server_name api.neurovision.ai;
    
    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### Scaling

For high-traffic scenarios:

```bash
# Run multiple workers
uvicorn src.app.main:app \
  --host 0.0.0.0 \
  --port 8000 \
  --workers 4
```

Or use a process manager like `gunicorn`:

```bash
gunicorn src.app.main:app \
  -w 4 \
  -k uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000
```

---

## 🛠️ Troubleshooting

### Model not loading

1. Ensure model file exists at specified path
2. Check model architecture matches (`MODEL_NAME`)
3. Verify file permissions

### CUDA errors

1. Check CUDA is available: `torch.cuda.is_available()`
2. Set `DEVICE=cpu` if GPU not available
3. Verify GPU drivers and CUDA version

### Memory issues

1. Reduce batch size for batch predictions
2. Use CPU if GPU memory is limited
3. Monitor memory usage

---

## 📁 Project Structure

```
NeuroVision AI/
├── src/
│   ├── app/              # 🚀 INFERENCE & API (Production)
│   │   ├── main.py       # FastAPI server
│   │   ├── inference.py  # Model inference logic
│   │   └── __init__.py
│   ├── training/         # 🎓 TRAINING ONLY (Not needed for deployment)
│   │   ├── train.py      # Training script
│   │   ├── trainer.py    # Training loop
│   │   ├── evaluate.py   # Evaluation script
│   │   └── losses.py     # Loss functions
│   ├── models/           # 🧠 MODEL DEFINITIONS (Shared)
│   │   ├── factory.py    # Model factory
│   │   ├── resnet_baseline.py
│   │   └── bayesian_resnet.py
│   └── utils/            # 🛠️ UTILITIES (Shared)
├── configs/              # ⚙️ Configuration files
├── artifacts/            # 📊 Logs & metrics (generated)
├── Dockerfile            # 🐳 Docker image
├── docker-compose.yaml   # 🐳 Docker compose config
└── requirements.txt      # 📦 Python dependencies
```

---

## ⚠️ Important Notes

### For Inference/Deployment:
- ✅ Only need: `src/app/`, `src/models/`, `requirements.txt`
- ✅ No training data required
- ✅ No notebooks required
- ✅ Trained model file must be present

### For Training:
- Use scripts in `src/training/`
- Requires dataset in `data/` directory
- See training documentation separately

---

## 📚 Additional Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [API Testing with Swagger UI](http://localhost:8000/docs)
- Training Guide: See `src/training/README.md`

---

## 🆘 Support

For issues and questions:
1. Check server logs: `docker-compose logs -f api`
2. Verify model and dependencies
3. Test with sample images first
