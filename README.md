# 🧠 NeuroVision AI - Brain Tumor Classification

**Research-grade deep learning framework for 2D brain tumor tissue detection with patient-level splits and TAR-based labeling.**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 🎯 Overview

NeuroVision AI provides a clean, modular pipeline for training and evaluating deep learning models on brain MRI data. The framework emphasizes:

- **Patient-Level Splits**: Prevents data leakage with proper train/val/test separation
- **TAR-Based Labeling**: Tumor Area Ratio ≥ 1% for tissue-level detection
- **3-Slice Stacking**: Pseudo-3D input (3-channel) from consecutive axial slices
- **Deterministic Baseline**: ResNet34 with reproducible training
- **Modular Architecture**: Clean separation for future extensions (Bayesian layers, attention)
- **Research-Grade Code**: Publication-ready with comprehensive documentation

---

## 📁 Project Structure

```
NeuroVision AI/
│
├── data/
│   ├── raw/                      # Raw BraTS dataset
│   ├── processed/                # Preprocessed slices
│   │   ├── train/
│   │   ├── val/
│   │   ├── test/
│   │   └── metadata.csv          # Slice metadata with TAR values
│   └── splits.json               # Patient-level split assignments
│
├── src/
│   ├── config.py                 # Configuration management
│   │
│   ├── data/
│   │   ├── extract_slices.py    # Preprocessing pipeline (documentation)
│   │   ├── dataset.py           # PyTorch Dataset for slices
│   │   └── transforms.py        # Augmentation pipelines
│   │
│   ├── models/
│   │   ├── resnet_baseline.py   # Baseline ResNet34
│   │   └── bayesian_resnet.py   # Bayesian ResNet34 (optional)
│   │
│   ├── training/
│   │   ├── train.py             # Main training script
│   │   ├── evaluate.py          # Evaluation script
│   │   ├── trainer.py           # Training loop class
│   │   └── losses.py            # Loss functions (Focal, BCE, Bayesian)
│   │
│   ├── evaluation/
│   │   ├── metrics.py           # Classification & calibration metrics
│   │   └── gradcam.py           # Grad-CAM++ visualization
│   │
│   ├── uncertainty/             # MC Dropout utilities (optional)
│   │   └── monte_carlo.py
│   │
│   └── utils/
│       ├── seed.py              # Reproducibility utilities
│       └── logger.py            # Logging & checkpointing
│
├── configs/
│   ├── baseline.yaml            # Baseline ResNet34 config
│   └── default.yaml             # Bayesian ResNet34 config
│
├── experiments/                  # Experiment outputs
│   └── baseline/
│
├── notebooks/                    # Jupyter notebooks
│   └── 2D/
│
├── results/                      # Evaluation results
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/Surya-Hariharan/NeuroVision-AI.git
cd NeuroVision-AI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

Core requirements:
```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
scikit-learn>=1.3.0
albumentations>=1.3.0
opencv-python>=4.8.0
pyyaml>=6.0
tqdm>=4.65.0
```

---

## 📊 Data Preparation

### Expected Data Format

The preprocessing pipeline extracts 2D slices from 3D BraTS volumes:

```
data/processed/
├── train/
│   ├── BraTS2021_01417_slice_001.npy   # Shape: (224, 224, 3)
│   ├── BraTS2021_01417_slice_002.npy
│   └── ...
├── val/
├── test/
└── metadata.csv
```

### Preprocessing Pipeline

The `src/data/extract_slices.py` documents the full pipeline:

1. **Patient-Level Splitting**: Load `splits.json` for train/val/test assignments
2. **Slice Extraction**: Extract 2D axial slices from FLAIR volumes
3. **TAR Calculation**: Compute Tumor Area Ratio for each slice
4. **Binary Labeling**: Label = 1 if TAR ≥ 1%, else 0
5. **3-Slice Stacking**: Stack consecutive slices as channels [i-1, i, i+1]
6. **Normalization**: Per-volume z-score normalization (see below)
7. **Save**: Write .npy files with metadata as float32

---

## 🧬 MRI Normalization Strategy

**IMPORTANT: MRI slices use z-score normalization, NOT ImageNet normalization.**

### Why Z-Score for MRI?

Medical imaging (MRI) has fundamentally different intensity distributions than natural RGB images:

- **MRI Data**: Grayscale, scanner-dependent intensities, tissue-specific contrast
- **Natural Images**: RGB color, 0-255 range, object recognition features
- **ImageNet Statistics**: Designed for RGB natural images, NOT medical imaging

Using ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) 
on MRI data causes distribution mismatch and suboptimal model performance.

### Correct Normaliza Pipeline

The preprocessing applies **per-volume z-score normalization** during slice extraction:

```python
# Per-volume z-score normalization
mean = volume.mean()
std = volume.std()
normalized = (volume - mean) / (std + 1e-8)

# Result: mean≈0, std≈1, range≈[-5, +5]
```

### Expected Data Properties

Saved .npy files should have:
- **dtype**: `float32`
- **shape**: `(3, H, W)` - grayscale duplicated to 3 channels (channels-first)
- **value range**: approximately `[-5, +5]` (z-score normalized)
- **mean**: approximately 0
- **std**: approximately 1

### ⚠️ Critical: No Additional Normalization

**Preprocessed .npy files are already z-score normalized. Do NOT apply any additional normalization during training or inference.**

- **transforms.py**: Only applies augmentations + tensor conversion (no normalization)
- **inference.py**: Applies z-score normalization for raw uint8 images, expects pre-normalized .npy files
- **dataset.py**: Loads pre-normalized tensors directly

### Verification

To verify your data is correctly normalized:
```bash
python verify_normalization.py
```

Expected output:
- Mean: ≈0 (within ±0.5)
- Std: ≈1 (within 0.5-2.0)
- Range: approximately [-5, +5]

### ResNet Compatibility

While ResNet was pretrained on ImageNet, it can fine-tune naturally on domain-specific normalized data:
- **First conv layer** learns new filters appropriate for z-score normalized MRI
- **Deeper layers** extract domain-agnostic features
- **No need to match ImageNet statistics** - the network adapts during training

---

## 🎓 Training

### Train Baseline Model

```bash
python -m src.training.train --config configs/baseline.yaml
```

### Configuration

Edit `configs/baseline.yaml`:

```yaml
experiment_name: "baseline_resnet34"
seed: 42

model:
  name: "BaselineResNet34"
  num_classes: 1
  dropout_p: 0.4

training:
  batch_size: 16
  epochs: 20
  learning_rate: 0.0001
  loss:
    type: "focal"              # or "weighted_bce" with class weights
    focal_alpha: 1.0
    focal_gamma: 2.0
```

### Outputs

Training produces:
- **Checkpoints**: `experiments/baseline_resnet34/checkpoints/`
- **Logs**: `experiments/baseline_resnet34/logs/`
- **Metrics**: Saved as JSON

---

## 📈 Evaluation

### Evaluate Trained Model

```bash
python -m src.training.evaluate \
    --checkpoint experiments/baseline/checkpoints/best_model.pth \
    --config configs/baseline.yaml \
    --test-data data/processed/X_test.npy \
    --test-labels data/processed/y_test.npy
```

### Metrics Computed

- **Classification**: Accuracy, Precision, Recall, F1, AUC-ROC
- **Calibration**: Expected Calibration Error (ECE), Maximum Calibration Error (MCE)

---

```
NeuroVision AI/
├── src/                          # Source code modules
│   ├── models/                   # Neural network architectures
│   │   ├── bayesian_resnet.py   # TumorNet34Bayes - Bayesian ResNet34 with attention
│   │   └── baseline_resnet.py   # BaselineResNet34 - Standard comparison model
│   │
│   ├── losses/                   # Loss functions
│   │   └── focal_loss.py        # FocalLoss + BayesianLoss (task + aleatoric + KL)
│   │
│   ├── uncertainty/              # Uncertainty quantification
│   │   └── monte_carlo.py       # MC Dropout inference for epistemic/aleatoric uncertainty
│   │
│   ├── evaluation/               # Metrics and interpretability
│   │   ├── metrics.py           # Classification metrics, calibration (ECE), early stopping
│   │   └── gradcam.py           # Grad-CAM++ visual explanations
│   │
│   ├── data/                     # Data loading and augmentation
│   │   ├── dataloader.py        # BrainTumorDataset, create_dataloaders()
│   │   └── augmentation.py      # Albumentations pipelines (train/val/TTA)
│   │
│   ├── training/                 # Training orchestration
│   │   └── trainer.py           # Trainer class with AMP, checkpointing, early stopping
│   │
│   └── utils/                    # Utilities
│       ├── seed.py              # set_seed(), reproducibility control
│       └── logging.py           # Experiment tracking, checkpointing
│
├── configs/                      # Experiment configurations
│   ├── default.yaml             # TumorNet34Bayes configuration
│   └── baseline.yaml            # BaselineResNet34 configuration
│
├── notebooks/                    # Jupyter notebooks for exploration
│   └── 2D/                      # 2D classification notebooks
│       ├── 01_preprocessing.ipynb
│       ├── 02_model_building.ipynb
│       ├── 03_training.ipynb
│       ├── 04_evaluation.ipynb
│       ├── 05_visualizations.ipynb
│       └── 06_inference_demo.ipynb
│
├── experiments/                  # Saved experiment results
├── results/                      # Evaluation outputs
│
├── train.py                      # Main training script
├── inference.py                  # Inference script with uncertainty & CAM
└── requirements.txt              # Python dependencies
```

## 🔧 Installation

### Prerequisites

- Python 3.8+
- CUDA 11.0+ (for GPU training)

### Setup

```bash
# Clone repository
git clone <repository-url>
cd "Neurovision AI"

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 🚀 Quick Start

### 1. Data Preparation

Prepare your data as NumPy arrays with the following structure:

```
data/
├── train/
│   ├── X_train.npy  # Shape: (N, H, W) or (N, H, W, 3)
│   └── y_train.npy  # Shape: (N,) - binary labels (0: no tumor, 1: tumor)
└── val/
    ├── X_val.npy
    └── y_val.npy
---

## 🧪 Models

### Baseline ResNet34

Standard deterministic model:
- **Backbone**: ResNet34 (ImageNet pretrained)
- **Classifier**: 3-layer MLP with dropout
- **Loss**: Focal Loss or Weighted BCE
- **Output**: Binary classification logits

**Usage**:
```python
from src.models import BaselineResNet34

model = BaselineResNet34(
    in_channels=3,
    num_classes=1,
    dropout_p=0.4,
    pretrained=True
)
```

### Bayesian ResNet34 (Optional)

Advanced model with uncertainty quantification:
- **Variational Bayesian Convolutions**: Weight uncertainty
- **Spatial Attention**: Multi-head attention with positional encoding
- **Aleatoric Uncertainty**: Separate head for data uncertainty
- **MC Dropout**: Epistemic uncertainty estimation

---

## 🔧 Key Features

### 1. Reproducibility

Full reproducibility with deterministic training:

```python
from src.utils import set_seed

set_seed(42, deterministic=True)  # Exact reproducibility
```

### 2. Class-Weighted Loss

Handle class imbalance:

```yaml
training:
  loss:
    type: "weighted_bce"
```

### 3. Modular Architecture

Clean separation enables easy extensions:
- Add Bayesian layers to baseline
- Integrate attention mechanisms
- Swap loss functions
- Modify augmentation pipelines

### 4. Configuration Management

Centralized configuration:

```python
from src.config import load_config

config = load_config('configs/baseline.yaml')
config.create_directories()
```

---

## 📝 Scientific Approach

### Patient-Level Splits

Prevents data leakage:
- All slices from one patient stay in one split
- Defined in `data/splits.json`
- Maintains distribution across anatomical variations

### TAR-Based Labeling

Tumor Area Ratio (TAR):
```
TAR = (tumor pixels / total pixels) × 100%
Label = 1 if TAR ≥ 1%, else 0
```

### 3-Slice Stacking

Pseudo-3D context:
- Center slice with adjacent slices: [i-1, i, i+1]
- Provides limited 3D context
- Compatible with 2D architectures

---

## 📄 License

MIT License - see [LICENSE](LICENSE) file.

---

## 🤝 Contributing

Contributions welcome! Fork the repository, create a feature branch, and open a Pull Request.

---

## 📧 Contact

**Repository**: [github.com/Surya-Hariharan/NeuroVision-AI](https://github.com/Surya-Hariharan/NeuroVision-AI)

For questions, open an issue on GitHub.

---

**Built with PyTorch** 🔥 | **Research-Grade** 🎓 | **Modular & Extensible** 🔧


Train the Bayesian model:

```bash
python train.py --config configs/default.yaml
```

Train the baseline model:

```bash
python train.py --config configs/baseline.yaml
```

Training outputs:
- Model checkpoints: `experiments/<experiment_name>/checkpoints/`
- Training logs: `experiments/<experiment_name>/logs/`
- Metrics: `experiments/<experiment_name>/metrics.json`

### 3. Inference

Run inference on a single image:

```bash
python inference.py \
    --config configs/default.yaml \
    --checkpoint experiments/<experiment_name>/checkpoints/best.pth \
    --input data/test_image.npy \
    --output results/predictions.json \
    --generate-cam
```

Run inference on a directory:

```bash
python inference.py \
    --config configs/default.yaml \
    --checkpoint experiments/<experiment_name>/checkpoints/best.pth \
    --input data/test/ \
    --output results/predictions.json
```

## 📊 Models

### TumorNet34Bayes

Advanced Bayesian ResNet34 with:
- **Variational Bayesian Convolutions**: Uncertainty-aware feature extraction
- **Multi-Head Spatial Attention**: Enhanced feature learning with positional encoding
- **Cross-Scale Fusion**: Learnable fusion of multi-resolution features (Layer2, 3, 4)
- **Aleatoric Uncertainty**: Separate head for data uncertainty estimation
- **Epistemic Uncertainty**: MC Dropout inference (default 20 samples)

**Loss Function**: Bayesian Loss = Focal Loss + Aleatoric Penalty + KL Divergence

### BaselineResNet34

Standard ResNet34 for fair comparison:
- Pre-trained ImageNet weights
- Standard focal loss (no Bayesian terms)
- Matched classifier architecture
- Same training hyperparameters as Bayesian model

## ⚙️ Configuration

Experiments are configured via YAML files. Key parameters:

```yaml
experiment_name: tumor_classification
seed: 42                          # Random seed
deterministic: true               # Reproducibility mode

model:
  name: TumorNet34Bayes          # or BaselineResNet34
  num_classes: 1                  # Binary classification
  pretrained: true                # ImageNet weights
  dropout_p: 0.4                  # Dropout probability

training:
  batch_size: 16
  epochs: 20
  learning_rate: 0.0001
  optimizer: AdamW
  weight_decay: 0.0001
  use_amp: true                   # Mixed precision training
  
  loss:
    type: bayesian                # or focal
    kl_weight: 1.0e-05           # KL divergence weight
    focal_alpha: 1.0              # Focal loss alpha
    focal_gamma: 2.0              # Focal loss gamma
  
  scheduler:
    type: CosineAnnealingWarmRestarts
    T_0: 5
    eta_min: 1.0e-06
  
  early_stopping:
    enabled: true
    patience: 5
    min_delta: 0.001

evaluation:
  mc_dropout_samples: 20          # MC Dropout samples
  calibration_bins: 15            # ECE calculation
```

## 🎯 Key Features

### Uncertainty Quantification

```python
from src.uncertainty import MCDropoutInference

mc_inference = MCDropoutInference(model, device)
result = mc_inference.predict(image_tensor, num_samples=20)

# Outputs:
# - mean_prob: Mean predicted probability
# - epistemic_uncertainty: Model uncertainty
# - aleatoric_uncertainty: Data uncertainty (Bayesian model only)
# - uncertainty_quantiles: Q25, Q50, Q75
```

### Visual Explanations

```python
from src.evaluation import GradCAMpp

gradcam = GradCAMpp(model, target_layer='encoder.layer4')
cam = gradcam.generate(image_tensor, target_class=1)
```

### Calibration Metrics

```python
from src.evaluation import compute_calibration

ece = compute_calibration(y_true, y_prob, bins=15)
```

## 📈 Evaluation Metrics

The framework computes comprehensive metrics:

- **Classification**: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Calibration**: Expected Calibration Error (ECE)
- **Uncertainty**: Epistemic and Aleatoric decomposition
- **Interpretability**: Grad-CAM++ heatmaps

## 🔬 Research Features

### Reproducibility

- Deterministic training with `torch.use_deterministic_algorithms(True)`
- Fixed random seeds across numpy, torch, CUDA
- Seeded DataLoader workers
- Config versioning for all experiments

### Experiment Tracking

All experiments are automatically logged with:
- Complete configuration (YAML)
- Training history (loss, AUC, learning rate)
- Best model checkpoint
- Final model checkpoint
- Timestamped directories

### Fair Baseline Comparison

Both models use:
- Identical hyperparameters
- Same data augmentation
- Same training schedule
- Same evaluation protocol

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@software{neurovision_ai,
  title={NeuroVision AI: Bayesian Deep Learning for Brain Tumor Classification},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact [your-email@example.com](mailto:your-email@example.com).

---

**Built with PyTorch** 🔥 | **Powered by Albumentations** 🎨 | **Research-Grade** 🎓

