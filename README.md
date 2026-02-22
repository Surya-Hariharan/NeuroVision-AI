# 🧠 NeuroVision AI - Brain Tumor Classification

A research-grade deep learning framework for 2D brain tumor classification with uncertainty quantification and interpretability.

## 🎯 Overview

NeuroVision AI provides a modular, reproducible pipeline for training and evaluating Bayesian deep learning models on medical brain imaging data. The framework emphasizes:

- **Uncertainty Quantification**: Monte Carlo Dropout for epistemic and aleatoric uncertainty estimation
- **Interpretability**: Grad-CAM++ visual explanations for model predictions
- **Fair Comparison**: Baseline ResNet34 alongside advanced Bayesian models
- **Reproducibility**: Config-driven experiments with deterministic training
- **Research-Grade Code**: Clean modular architecture suitable for publication

## 📁 Project Structure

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
```

Update data paths in your config file (`configs/default.yaml` or `configs/baseline.yaml`).

### 2. Training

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

