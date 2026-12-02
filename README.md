# NeuroVision AI

NeuroVision AI scores axial FLAIR slices within known glioma studies. The web demo ranks slices from a prepared BraTS-style `.nii.gz` volume using a single ResNet34 checkpoint. The score targets at least 576 mm² of reference mask coverage on the center slice.

## Train and run the FLAIR app

Install the Python dependencies with a CUDA-enabled PyTorch build if training on an NVIDIA GPU. Reuse the patient indexes in `artifacts/dataset_split`. To rebuild a missing index from the project root in PowerShell, run:

```powershell
$assignments = Join-Path $env:TEMP 'neurovision-brats2021-assignments.json'
git show 2bf995f:data/splits.json | Set-Content -LiteralPath $assignments -Encoding utf8
python src/data/build_brats_index.py --assignments $assignments
```

```text
python -m src.training.train_flair
python -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000
python -m flask --app backend/app.py run --host 127.0.0.1 --port 5000
```

Run the servers in separate terminals. In `frontend/`, run `npm ci` and `npm run dev`, then open the Research Demo and choose a prepared FLAIR volume. Training saves `results/flair_resnet34/model.pt`, `metrics.json`, and `test_predictions.csv`. FastAPI reads that checkpoint by default. Set `FLAIR_MODEL_PATH` to serve a checkpoint saved elsewhere.

- [Data exploration](notebooks/01_data_exploration.ipynb) inspects the split, slice labels, and an example with its mask.
- [Model training](notebooks/02_model_training.ipynb) starts the same trainer and reads its output.
- [Held-out evaluation](notebooks/03_model_evaluation.ipynb) reads saved predictions and plots the operating characteristics.
- [Model inference](notebooks/04_model_inference.ipynb) uses the saved checkpoint and volume scoring code from FastAPI.

## BraTS 2021 dataset and orientation

The local dataset has 1,251 cases. Each contains a 3D FLAIR, T1, contrast-enhanced T1, and T2 scan, plus a co-registered glioma segmentation mask. The previous project split assigned 875 cases to training and 188 each to validation and test, with zero patient ID overlap. The manifest is available in Git history at `2bf995f:data/splits.json`. [BraTS 2021 challenge](https://www.med.upenn.edu/cbica/brats2021/)

All 6,255 local NIfTI headers have a 240 × 240 × 155 grid and 1 mm isotropic spacing. The effective voxel-to-world affine was identical across files. Its linear part is `diag(-1, -1, +1)` with translation `(0, 239, 0)` in RAS world coordinates. The stored voxel axes increase toward left, posterior, and superior. Of these headers, 3,324 use qform alone and 2,931 store both qform and sform. The two transforms agree wherever both are present.

In NiiVue, open a FLAIR file and optionally add its matching segmentation as an overlay. Use the multiplanar layout to see axial (top-down), coronal (front-facing), and sagittal (side) slices from the same volume. The slice model uses the stored axial axis and takes three neighboring FLAIR slices. A sagittal or coronal screenshot lacks the model’s expected axial slices. [NiiVue layouts and slice types](https://niivue.com/docs/layouts/)

BraTS inputs have already been registered, resampled, and skull-stripped. Incoming scans need a separate validation of modality, orientation, spacing, alignment, and preprocessing before model evaluation. A PNG or JPEG upload lacks the affine and adjacent-slice context.

The local `data/` directory contains only `raw/`. The FLAIR trainer reads the original volumes and the axial indexes directly. The earlier array-based workflow remains available for historical experiments when its inputs are present.

## 🏗 System Architecture

**NeuroVision AI employs a modular 5-layer medical AI architecture:**

```
┌─────────────────────────────────────────────────────────────────────┐
│                  Jupyter Notebooks (Development)                    │
│  • 01_data_exploration.ipynb    • 02_model_training.ipynb           │
│  • 03_model_evaluation.ipynb     • 04_model_inference.ipynb         │
└──────────────────────┬──────────────────────────────────────────────┘
                       │ Interactive Research & Experimentation
                       ↓
┌─────────────────────────────────────────────────────────────────────┐
│                   FastAPI REST API (Port 8000)                      │
│  • /predict - Model inference  • /health - Status check             │
│  • /predict/visualization - GradCAM generation                      │
│  • OpenAPI/Swagger documentation at /docs                           │
└──────────────────────┬──────────────────────────────────────────────┘
                       │ RESTful HTTP/JSON Communication
        ┌──────────────┴──────────────┬──────────────────┐
        │                             │                  │
        ↓                             ↓                  ↓
┌──────────────────┐          ┌──────────────────┐  ┌──────────────┐
│  Model Manager   │          │ Uncertainty      │  │  Grad-CAM    │
│  • Load models   │          │ Quantification   │  │  Explainer   │
│  • Inference     │          │ • MC Dropout     │  │  • Heatmaps  │
│  • Batch process │          │ • Bayesian NN    │  │  • Overlay   │
└────────┬─────────┘          └────────┬─────────┘  └──────┬───────┘
         │                             │                   │
         ↓                             ↓                   ↓
┌─────────────────────────────────────────────────────────────────────┐
│                   PyTorch Deep Learning Engine                      │
│  ┌──────────────────┐  ┌──────────────────┐  ┌─────────────────┐    │
│  │  BaselineResNet34│  │  TumorNet34Bayes │  │  Data Loaders   │    │
│  │  • 21M params    │  │  • Variational   │  │  • Batch iter.  │    │
│  │  • Dropout 0.5   │  │  • KL divergence │  │  • GPU pinning  │    │
│  └──────────────────┘  └──────────────────┘  └─────────────────┘    │
│         │                       │                      │            │
│         └───────────────────────┴──────────────────────┘            │
│                                 ↓                                   │
│                        ┌──────────────────┐                         │
│                        │   CUDA/cuDNN     │                         │
│                        │   GPU Accel.     │                         │
│                        └──────────────────┘                         │
└─────────────────────────────────────────────────────────────────────┘
                                 │
                                 ↓
┌─────────────────────────────────────────────────────────────────────┐
│                   Data & Model Storage Layer                        │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  data/raw/brats2021/                                        │    │
│  │  • MRI volumes and segmentation masks                     │    │
│  │  • Training inputs need regeneration                       │    │
│  └─────────────────────────────────────────────────────────────┘    │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  results/checkpoints/                                       │    │
│  │  • best_model.pth • training_history.json                   │    │
│  │  • model_state_dict • optimizer_state_dict                  │    │
│  └─────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
```

**Processing Pipeline:**
1. **Data Ingestion**: Load BraTS2021 MRI scans → Z-score normalization → NumPy arrays
2. **Model Training**: PyTorch DataLoader → ResNet34 forward pass → Loss computation → Backpropagation
3. **Inference**: Load checkpoint → Monte Carlo sampling → Aggregate predictions → Uncertainty quantification
4. **Visualization**: GradCAM++ → Backward pass → Gradient extraction → Heatmap generation → Overlay
5. **Evaluation**: Predictions → Metrics calculation → ROC curves → Patient-level aggregation → Report generation

---

## 🖥 Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Deep Learning Framework** | PyTorch 2.0+ | GPU-accelerated neural network training and inference |
| **Model Architecture** | ResNet34 | Proven CNN architecture for medical image classification |
| **Uncertainty Quantification** | MC Dropout + Bayesian NN | Dual approach for epistemic & aleatoric uncertainty |
| **Explainable AI** | GradCAM++ | Visual explanations through gradient-based heatmaps |
| **Dataset** | BraTS2021 | Brain Tumor Segmentation Challenge 2021 MRI scans |
| **Data Processing** | NumPy + OpenCV | Efficient array operations and image preprocessing |
| **API Framework** | FastAPI | High-performance async REST API with auto documentation |
| **Configuration** | YAML + Pydantic | Type-safe configuration management |
| **Logging** | Python logging + RotatingFileHandler | Structured log management with automatic rotation |
| **Metrics** | scikit-learn | Classification metrics and ROC analysis |
| **Visualization** | Matplotlib + Seaborn | Static plotting and statistical visualizations |
| **Interactive Notebooks** | Jupyter + IPython | Research and experimentation environment |
| **Testing** | pytest | Unit and integration testing framework |
| **Containerization** | Docker + Docker Compose | Reproducible deployment environments |
| **GPU Acceleration** | CUDA 11.8+ + cuDNN | NVIDIA GPU compute for fast training/inference |
| **Environment Management** | venv + pip | Isolated Python dependency management |
| **Version Control** | Git + GitHub | Source code management and collaboration |

---

## 📁 Project Structure

```
NeuroVision AI/
├── 📁 src/                          # 🧠 Core ML Source Code
│   ├── __init__.py
│   ├── config.py                    # Configuration management
│   ├── 📁 app/                      # FastAPI Application
│   │   ├── __init__.py
│   │   ├── main.py                  # FastAPI server & routes
│   │   └── inference.py             # Model inference engine
│   ├── 📁 models/                   # Neural Network Architectures
│   │   ├── __init__.py
│   │   ├── factory.py               # Model factory pattern
│   │   ├── resnet_baseline.py       # Standard ResNet34
│   │   └── bayesian_resnet.py       # Bayesian ResNet34 (TumorNet34Bayes)
│   ├── 📁 data/                         # Local dataset storage
│   └── 📁 raw/brats2021/            # NIfTI volumes and masks
│
├── 📁 configs/                      # ⚙️ Configuration Files
│   ├── default.yaml                 # Default hyperparameters
│   ├── baseline.yaml                # Baseline ResNet34 config
│   └── baseline_validation.yaml     # Validation-only config
│
├── 📁 results/                      # 💾 Training Outputs
│   ├── 📁 checkpoints/              # Saved model weights
│   │   ├── best_model.pth           # Best validation loss checkpoint
│   │   └── notebook_training/       # Notebook-trained models
│   └── 📁 visualizations/           # Generated plots & figures
│       ├── training_history.png
│       ├── roc_curves.png
│       └── confusion_matrix.png
│
├── 📁 artifacts/                    # 📈 Experiment Artifacts
│   ├── logs/                        # Training logs
│   ├── metrics/                     # Saved metrics JSON
│   └── validation/                  # Validation results
│
├── 📁 experiments/                  # 🧪 Experimental Scripts
│
├── 📄 docker-compose.yaml           # 🐳 Docker orchestration
├── 📄 Dockerfile                    # Docker image build config
├── 📄 requirements.txt              # Python dependencies (prod)
├── 📄 requirements-prod.txt         # Minimal production requirements
├── 📄 example_mc_dropout.py         # MC Dropout usage example
├── 📄 example_patient_level_eval.py # Patient-level evaluation
├── 📄 validate_patient_eval.py      # Validation script
├── 📄 LICENSE                       # MIT License
└── 📄 README.md                     # This file
```

---

## 🚀 Quick Start

### Prerequisites
- **Python**: 3.8+ (3.11 recommended)
- **CUDA**: 11.8+ (for GPU acceleration)
- **GPU**: NVIDIA GPU with 4GB+ VRAM (optional but recommended)
- **RAM**: 8GB minimum, 16GB+ recommended
- **Disk Space**: 5GB for dataset + models

### Installation

**Complete setup guide:** [docs/setup.md](./docs/setup.md)

```bash
# 1. Clone repository
git clone https://github.com/Surya-Hariharan/NeuroVision-AI.git
cd NeuroVision-AI

# 2. Create virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Verify PyTorch CUDA (GPU users)
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

# 5. Verify installation
python -c "from src.models.resnet_baseline import BaselineResNet34; print('✅ Installation successful!')"
```

### Quick Training Run

Run this command after regenerating the training and validation inputs.

```bash
# Train baseline model (CPU/GPU auto-detected)
python -m src.training.train --config configs/baseline.yaml

# Monitor training progress
tail -f logs/training.log

# Training outputs:
# - Model checkpoint: results/checkpoints/best_model.pth
# - Training history: results/training_history.json
# - Logs: logs/training.log
```

### Quick Inference

```python
import torch
import numpy as np
from src.models.resnet_baseline import BaselineResNet34
from src.uncertainty.monte_carlo import MCDropout

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = BaselineResNet34(num_classes=1, dropout_p=0.5)
checkpoint = torch.load('results/checkpoints/best_model.pth', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()

# Load sample image
X_val = np.load('data/processed_zscore_v1/X_val.npy', mmap_mode='r')
sample = torch.FloatTensor(X_val[0]).unsqueeze(0).to(device)

# Standard inference
with torch.no_grad():
    output = model(sample)
    prob = torch.sigmoid(output).item()
    print(f"Prediction probability: {prob:.4f}")

# Monte Carlo Dropout uncertainty
mc_dropout = MCDropout(model=model, n_samples=30, device=device)
results = mc_dropout.predict_with_uncertainty(sample)
print(f"Mean probability: {results['mean_prob']:.4f}")
print(f"Epistemic uncertainty: {results['epistemic_uncertainty']:.4f}")
print(f"Aleatoric uncertainty: {results['aleatoric_uncertainty']:.4f}")
```

### Running Jupyter Notebooks

```bash
# Install Jupyter (if not already installed)
pip install jupyter ipykernel

# Register virtual environment as Jupyter kernel
python -m ipykernel install --user --name=neurovision --display-name="NeuroVision AI"

# Start Jupyter
jupyter notebook

# Open notebooks in notebooks/ directory
# Recommended order:
# 1. 01_data_exploration.ipynb
# 2. 02_model_training.ipynb
# 3. 03_model_evaluation.ipynb
# 4. 04_model_inference.ipynb
```

### FastAPI Server

```bash
# Start FastAPI backend
python -m src.app.main

# Server runs on http://localhost:8000
# API documentation: http://localhost:8000/docs
# Health check: curl http://localhost:8000/health

# Example prediction request
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"image_path": "data/processed/val/sample_01.npy"}'
```

---

## Model architectures and evidence

### Baseline ResNet34

| Component | Specification |
|-----------|--------------|
| **Architecture** | ResNet34 with modified classifier |
| **Input Shape** | (batch_size, 3, 240, 240) |
| **Parameters** | 21,289,665 total, all trainable |
| **Layers** | conv1 → layer1-4 → avgpool → fc (512 → dropout → 1) |
| **Dropout** | 0.5 dropout rate before final classification |
| **Activation** | ReLU (intermediate), Sigmoid (output) |
| **Loss Function** | Binary Cross-Entropy (BCE) |
| **Optimizer** | Adam (lr=1e-4, weight_decay=1e-4) |
| **Training Time** | ~30 minutes on RTX 3070 (10 epochs) |

### Bayesian ResNet34 (TumorNet34Bayes)

| Component | Specification |
|-----------|--------------|
| **Architecture** | Variational Bayesian ResNet34 |
| **Variational Layers** | Conv2d replaced with Bayesian equivalents |
| **Output** | (logits, log_variance, kl_divergence) |
| **Prior** | Gaussian prior on weights |
| **Posterior** | Learned Gaussian distribution |
| **KL Regularization** | Weighted KL divergence loss |
| **Uncertainty** | Weight uncertainty + predictive variance |

### Available evidence

A slice-index lookup trained on the full local train export reached 0.903 validation and 0.912 test AUROC without reading MRI pixels. Use it as a comparison for the next image model. Earlier experiment records are available in Git history at commit `77907e4`. The current checkout has no trained weights or saved held-out model predictions.

## 🐳 Docker Deployment

### Quick Docker Start

```bash
# Build Docker image
docker build -t neurovision-ai:latest .

# Run container with GPU support
docker run --gpus all -p 8000:8000 neurovision-ai:latest

# Or use Docker Compose
docker-compose up -d
```

### Docker Compose Configuration

The provided `docker-compose.yaml` includes:
- **PyTorch Environment**: Python 3.11 with CUDA 11.8
- **FastAPI Server**: Exposed on port 8000
- **Volume Mounts**: Data, models, logs persisted
- **GPU Support**: NVIDIA runtime for CUDA acceleration
- **Health Checks**: Automatic container restart on failures
- **Environment Variables**: Configurable model paths and settings

```yaml
services:
  ml-backend:
    image: neurovision-ai:latest
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data
      - ./results:/app/results
      - ./logs:/app/logs
    environment:
      - MODEL_PATH=/app/results/checkpoints/best_model.pth
      - CUDA_VISIBLE_DEVICES=0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

### Docker Image Layers

```dockerfile
FROM pytorch/pytorch:2.0.1-cuda11.8-cudnn8-runtime

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libglib2.0-0 libsm6 libxext6 libxrender-dev

# Copy requirements and install Python packages
COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

# Copy application code
COPY src/ /app/src/
COPY configs/ /app/configs/

WORKDIR /app
CMD ["python", "-m", "src.app.main"]
```

---

## 🧪 Testing & Validation

### Run Unit Tests

```bash
# Run all tests
python -m pytest src/ -v

# Run specific test modules
python -m pytest src/models/ -v       # Model tests
python -m pytest src/evaluation/ -v   # Evaluation tests
python -m pytest src/uncertainty/ -v  # Uncertainty tests

# Run with coverage
python -m pytest --cov=src --cov-report=html
open htmlcov/index.html  # View coverage report
```

### Model Validation Scripts

```bash
# Validate patient-level evaluation
python validate_patient_eval.py

# Example MC Dropout usage
python example_mc_dropout.py

# Example patient-level evaluation
python example_patient_level_eval.py
```

### API Endpoint Testing

```bash
# Health check
curl http://localhost:8000/health

# Test prediction (with saved image path)
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"image_path": "data/processed/val/BraTS2021_00002_slice_010.npy"}'

# Test prediction with visualization
curl -X POST "http://localhost:8000/predict/visualization" \
  -H "Content-Type: application/json" \
  -d '{"image_path": "data/processed/val/BraTS2021_00002_slice_010.npy", "save_path": "gradcam_output.png"}'
```

### Interactive API Documentation

Once FastAPI is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## Performance measurement

Measure predictive performance and latency after rebuilding the dataset pipeline and saving the checkpoint and held-out predictions. Report input format, hardware, batch size, and whether visualization and uncertainty sampling ran.

## 🚨 Troubleshooting

### CUDA / GPU Issues

```bash
# Verify CUDA installation
nvidia-smi

# Check PyTorch CUDA availability
python -c "import torch; print(torch.cuda.is_available()); print(torch.version.cuda)"

# If CUDA not available, reinstall PyTorch
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Common error: "CUDA out of memory"
# Solution: Reduce batch size in config file or use gradient accumulation
```

### Import Errors

```bash
# Module not found: 'src'
# Solution: Run from project root, ensure PYTHONPATH is set
export PYTHONPATH="${PYTHONPATH}:$(pwd)"  # Linux/Mac
$env:PYTHONPATH="$PWD"  # Windows PowerShell

# Alternative: Install package in editable mode
pip install -e .
```

### Model Loading Errors

```bash
# RuntimeError: Error loading checkpoint
# Cause: Model architecture changed or CUDA/CPU mismatch
# Solution: Load with map_location
checkpoint = torch.load('model.pth', map_location='cpu')

# KeyError: Missing keys in state_dict
# Solution: Use strict=False if architecture slightly differs
model.load_state_dict(checkpoint['model_state_dict'], strict=False)
```

### Data Loading Issues

```bash
# FileNotFoundError: X_train.npy not found
# Solution: Ensure data is in correct directory
ls data/processed_zscore_v1/  # Should show X_train.npy, y_train.npy, etc.

# ValueError: Cannot load file containing pickled data
# Solution: NumPy version mismatch, try:
pip install --upgrade numpy
# Or use allow_pickle=True (if data is trusted)
X_train = np.load('X_train.npy', allow_pickle=True)
```

### Jupyter Notebook Kernel Issues

```bash
# Kernel crashes or restarts unexpectedly
# Cause: Out of memory or incompatible package versions
# Solution 1: Restart kernel and clear output
# Jupyter: Kernel → Restart & Clear Output

# Solution 2: Increase memory limit (Docker)
docker run --memory=16g --gpus all neurovision-ai

# Solution 3: Use memory-mapped arrays
X_val = np.load('X_val.npy', mmap_mode='r')  # Read-only, doesn't load into RAM
```

### Windows-Specific Issues

```powershell
# Error: KMP_DUPLICATE_LIB_OK
# Solution: Set environment variable before running
$env:KMP_DUPLICATE_LIB_OK="TRUE"

# Or add to .env file
echo "KMP_DUPLICATE_LIB_OK=TRUE" >> .env

# Long path issues (Windows)
# Enable long paths in Windows registry or use shorter paths
git config --system core.longpaths true
```

---

## 📖 Documentation

### Comprehensive Guides

- [System architecture](docs/architecture.md)
- [Backend setup and API](docs/backend.md)
- [Frontend setup](docs/frontend.md)

### Code Examples

**Training a Custom Model:**
```python
from src.training.trainer import Trainer
from src.models.resnet_baseline import BaselineResNet34
from src.data.dataset import BrainTumorDataset
from torch.utils.data import DataLoader
import torch.optim as optim

# Initialize model
model = BaselineResNet34(num_classes=1, dropout_p=0.5)

# Create datasets
train_dataset = BrainTumorDataset('data/processed_zscore_v1', split='train')
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

# Setup optimizer and loss
optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
criterion = torch.nn.BCEWithLogitsLoss()

# Train
trainer = Trainer(model, criterion, optimizer, device='cuda')
history = trainer.train(train_loader, val_loader, epochs=10)
```

**Patient-Level Evaluation:**
```python
from src.evaluation.metrics import calculate_patient_level_metrics

# predictions: dict with patient_id → list of slice predictions
predictions = {
    'BraTS2021_00002': [0.8, 0.7, 0.9, 0.85],  # 4 slices
    'BraTS2021_00003': [0.2, 0.1, 0.15],        # 3 slices
}

# Aggregate using majority voting
patient_metrics = calculate_patient_level_metrics(
    predictions, 
    true_labels={'BraTS2021_00002': 1, 'BraTS2021_00003': 0},
    aggregation='majority'
)
print(f"Patient-level accuracy: {patient_metrics['accuracy']:.3f}")
```

---

## Research roadmap

1. Rebuild the training inputs from the verified patient split and preserve the patient ID and center-slice index for each row.
2. Train and evaluate the deterministic baseline on the held-out patients. Compare it with the slice-index baseline.
3. Align the app's input with the validated FLAIR preprocessing. Evaluate uncertainty and Grad-CAM separately.
4. Evaluate speed and generalization on the intended input population before a live deployment.

## 🤝 Contributing

We welcome contributions from the medical AI and deep learning community! Here's how to get started:

### Development Setup

```bash
# 1. Fork the repository on GitHub
# 2. Clone your fork
git clone https://github.com/your-username/NeuroVision-AI.git
cd NeuroVision-AI

# 3. Create feature branch
git checkout -b feature/amazing-medical-ai-feature

# 4. Install development dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt  # Additional dev tools (pytest, black, flake8)

# 5. Make your changes and test thoroughly
# Run tests:
python -m pytest src/tests/
# Check code style:
black src/ --check
flake8 src/

# 6. Commit using conventional commits
git commit -m 'feat: Add tumor segmentation model'
git commit -m 'fix: Correct GradCAM dimension mismatch'
git commit -m 'docs: Update API documentation'

# 7. Push and open Pull Request
git push origin feature/amazing-medical-ai-feature
```

### Contribution Guidelines

- **🐛 Bug Reports**: Use GitHub Issues with:
  - Clear description of the bug
  - Steps to reproduce
  - Expected vs actual behavior
  - Environment details (OS, Python version, PyTorch version, GPU)
  - Error messages and stack traces

- **💡 Feature Requests**: Describe:
  - The problem your feature solves
  - Proposed implementation approach
  - Potential use cases in medical AI
  - Impact on clinical workflow

- **📚 Documentation**: Help improve:
  - READMEs and setup guides
  - API documentation
  - Jupyter notebook comments and markdown
  - Architecture diagrams

- **🧪 Testing**: Add tests for:
  - New model architectures
  - Data preprocessing functions
  - Evaluation metrics
  - API endpoints
  - Maintain >80% code coverage

- **🏥 Medical Domain Expertise**: Contributions from:
  - Radiologists and clinicians
  - Medical imaging researchers
  - Healthcare AI practitioners
  - Medical dataset curators

### Code Standards

- **Python**: Follow PEP 8, use type hints, add comprehensive docstrings (NumPy/Google style)
- **PyTorch**: Follow PyTorch conventions, use modern APIs (DataLoader, Lightning)
- **Git**: Use conventional commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`)
- **Testing**: pytest for unit tests, maintain >80% coverage for core modules
- **Documentation**: Update docstrings, README, and architecture docs with changes

### Areas We Need Help

| Area | Priority | Skillset Needed |
|------|----------|----------------|
| **3D Medical Imaging** | High | 3D CNNs, volumetric analysis |
| **Clinical Validation** | High | Medical expertise, clinical trials |
| **Model Optimization** | Medium | PyTorch quantization, ONNX, TensorRT |
| **Multi-Modal Fusion** | Medium | Multi-input networks, attention mechanisms |
| **Frontend Development** | Medium | React, medical UI/UX design |
| **Federated Learning** | Low | Distributed ML, privacy-preserving techniques |

### Research Collaboration

**We're interested in collaborating on:**
- 🤝 Academic research papers
- 🏥 Clinical validation studies
- 📊 Benchmark dataset creation
- 🔬 Novel uncertainty quantification methods
- 🌍 Multi-center prospective studies

**Contact for collaboration:** suryahariharan2006@gmail.com

---

## 📜 License & Legal

This project is licensed under the **MIT License** – see the [LICENSE](LICENSE) file for details.

### Attribution Requirements
- Retain copyright notice and license in derivatives
- Credit original author: **Surya Hariharan**
- Link to original repository: https://github.com/Surya-Hariharan/NeuroVision-AI

### Third-party Licenses
- **PyTorch**: BSD-3-Clause License
- **BraTS2021 Dataset**: CC BY-NC-SA 4.0 (Academic/Research use only)
- **NumPy/SciPy**: BSD License
- **Matplotlib**: PSF License
- **FastAPI**: MIT License
- **scikit-learn**: BSD-3-Clause License

### Medical Disclaimer

⚠️ **IMPORTANT MEDICAL DISCLAIMER** ⚠️

**NeuroVision AI is a research tool and NOT approved for clinical diagnosis.**

- ❌ Not FDA-approved or CE-marked for clinical use
- ❌ Not a substitute for professional medical judgment
- ❌ Not validated in prospective clinical trials
- ✅ Intended for research and educational purposes only
- ✅ All clinical decisions MUST be made by qualified medical professionals
- ✅ AI predictions should be used as supplementary information only

**By using this software, you agree that:**
- The developers are not liable for any medical decisions or outcomes
- This tool is experimental and may produce incorrect predictions
- Clinical validation is required before any clinical deployment
- You will comply with all applicable medical device regulations (FDA, EU MDR, etc.)
- You will obtain necessary IRB/ethics approvals for research use

### Research uploads

The Flask demo retains original images and overlays in memory and exposes them through its prediction history API. Use de-identified research samples only.

### Citation

If you use NeuroVision AI in your research, please cite:

```bibtex
@software{neurovision_ai_2026,
  author = {Surya Hariharan},
  title = {NeuroVision AI: Research Prototype for Glioma MRI Slice Flagging},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/Surya-Hariharan/NeuroVision-AI},
  doi = {10.5281/zenodo.XXXXXXX},
  keywords = {deep-learning, medical-imaging, uncertainty-quantification, explainable-ai, brain-tumor, pytorch, bayesian-neural-networks, gradcam}
}
```

---

## 📞 Contact & Support

### Main Developer

**Surya Hariharan**  
- 🐙 **GitHub**: [@Surya-Hariharan](https://github.com/Surya-Hariharan)
- 💼 **LinkedIn**: [Surya HA](https://www.linkedin.com/in/surya-ha-9a0a5a291/)
- 📧 **Email**: suryahariharan2006@gmail.com
- 🌐 **Portfolio**: [Coming Soon]

### Project Links

- **🌐 Repository**: [NeuroVision-AI on GitHub](https://github.com/Surya-Hariharan/NeuroVision-AI)
- **📚 Documentation**: [Complete Documentation](./docs/)
- **🐛 Issues**: [Report Bugs](https://github.com/Surya-Hariharan/NeuroVision-AI/issues)
- **💬 Discussions**: [Community Forum](https://github.com/Surya-Hariharan/NeuroVision-AI/discussions)
- **📊 Project Board**: [Roadmap & Tasks](https://github.com/Surya-Hariharan/NeuroVision-AI/projects)

### Getting Help

1. **📖 Check Documentation**: Start with this README and the `/docs` directory
2. **🔍 Search Issues**: Look for existing solutions in [GitHub Issues](https://github.com/Surya-Hariharan/NeuroVision-AI/issues)
3. **💬 Ask Questions**: Use [GitHub Discussions](https://github.com/Surya-Hariharan/NeuroVision-AI/discussions) for general Q&A
4. **🐛 Report Bugs**: Create detailed bug reports with reproducible examples
5. **📧 Direct Contact**: Email for collaboration, research partnerships, or security issues

### Community Guidelines

- **🤝 Be Respectful**: Treat all community members with respect and professionalism
- **📝 Be Descriptive**: Provide clear, detailed information in issues and discussions
- **🧪 Share Findings**: Contribute back improvements, bug fixes, and research results
- **🏥 Clinical Focus**: Remember this impacts patient care - prioritize safety and accuracy
- **🔬 Research Ethics**: Follow ethical guidelines for medical AI research

### Support the Project

- ⭐ **Star** the repository if you find it useful
- 🐛 **Report bugs** and suggest improvements
- 📝 **Contribute** - See [Contributing Guidelines](#-contributing)
- 💬 **Spread the word** - Share with medical AI researchers
- 🎓 **Academic citations** - Cite our work in your papers
- 💼 **Industry partnerships** - Contact for commercial collaboration

### Frequently Asked Questions (FAQ)

**Q: Can I use this for clinical diagnosis?**  
A: No, NeuroVision AI is a research tool only. Clinical deployment requires extensive validation, regulatory approval (FDA/CE), and medical oversight.

**Q: What dataset should I use for training?**  
A: We use BraTS2021 (Brain Tumor Segmentation Challenge). You can also use your own institutional data after proper de-identification and IRB approval.

**Q: How do I interpret uncertainty values?**  
A: The current entropy and dropout statistics are experimental. A decision threshold has yet to be validated.

**Q: Can I deploy this on cloud platforms (AWS, Azure, GCP)?**  
A: See the [backend guide](docs/backend.md#deployment) for options to host a research demo.

**Q: How do I add new tumor types?**  
A: A tumor-type model requires a separate cohort with labels for each tumor type and an evaluation designed for that task.

**Q: Is GPU required?**  
A: CPU and CUDA paths are available. Measure latency on the hardware and workload you intend to use.

**Q: How do I contribute medical imaging data?**  
A: Contact us at suryahariharan2006@gmail.com with dataset details. All data must be de-identified and have appropriate research permissions.

---

### 📚 Related Projects & Resources

**Medical AI Repositories:**
- [MONAI](https://github.com/Project-MONAI/MONAI) - Medical Open Network for AI
- [MedicalNet](https://github.com/Tencent/MedicalNet) - 3D Medical Image Pre-training
- [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) - Self-adapting medical segmentation

**Uncertainty Quantification:**
- [Uncertainty Toolbox](https://github.com/uncertainty-toolbox/uncertainty-toolbox)
- [Deep Ensembles](https://github.com/axelbrando/Mixture-of-Gaussian-Likelihoods-for-Neural-Networks)
- [Bayesian Deep Learning Papers](https://github.com/johnsoom/Bayesian-Deep-Learning-Papers)

**Explainable AI:**
- [Captum](https://github.com/pytorch/captum) - Model interpretability for PyTorch
- [GradCAM](https://github.com/jacobgil/pytorch-grad-cam) - Various CAM implementations
- [SHAP](https://github.com/slundberg/shap) - SHapley Additive exPlanations

**Medical Datasets:**
- [BraTS Challenge](http://braintumorsegmentation.org/) - Brain Tumor Segmentation
- [RSNA Brain Tumor](https://www.kaggle.com/c/rsna-miccai-brain-tumor-radiogenomic-classification)
- [Medical Segmentation Decathlon](http://medicaldecathlon.com/)

---

### 💖 Acknowledgments

Special thanks to:
- **BraTS Challenge Organizers** - For providing high-quality medical imaging datasets
- **PyTorch Team** - For the exceptional deep learning framework
- **Medical AI Community** - For advancing responsible AI in healthcare
- **Open Source Contributors** - For building the tools that make this possible

---

**🔬 "In God we trust, all others must bring data." – W. Edwards Deming**

© 2026 Surya Hariharan. Released under MIT License. All rights reserved.
