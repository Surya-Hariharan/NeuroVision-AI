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

### 1.1 Folder Hierarchy Map

```
NeuroVision AI/
├── backend/           ✅ FastAPI REST API with JWT auth
│   ├── main.py       → Entry point, CORS config
│   ├── database.py   → SQLAlchemy ORM (User/Prediction)
│   ├── schemas.py    → Pydantic validation models
│   ├── utils.py      → JWT, hashing, model loaders
│   ├── routes/       → Modular routing (auth, predict, history)
│   └── services/     → Database service layer
│
├── core/             ✅ ML model implementations
│   ├── 2D architecture/
│   │   ├── model.py       → TumorNet34Bayes (ResNet34 + Bayesian Conv + Attention)
│   │   ├── train.py       → Training loop with AMP, focal loss, early stopping
│   │   ├── inference.py   → MC Dropout, Grad-CAM++, uncertainty quantification
│   │   └── utils.py       → FocalLoss, ECE, augmentations
│   │
│   └── 3D architecture/
│       ├── model_3d.py         → U-Net 3D with instance norm, attention
│       ├── train_3d.py         → Complete training pipeline (AMP, schedulers)
│       ├── inference_3d.py     → TTA, sliding window, uncertainty
│       ├── dataset_3d.py       → BraTS dataset loader (T1/T1CE/T2/FLAIR)
│       ├── preprocess_3d.py    → Skull stripping, bias correction, normalization
│       ├── postprocess_3d.py   → Morphological ops, component filtering
│       ├── metrics_3d.py       → Dice, IoU, Hausdorff, surface distance
│       ├── visualize_3d.py     → Multi-planar views, 3D rendering
│       └── utils_3d.py         → Config, logging, device detection
│
├── frontend/         ✅ React + TypeScript + TailwindCSS
│   ├── src/
│   │   ├── pages/Index.tsx         → Main landing page
│   │   ├── components/
│   │   │   ├── ImageUploader.tsx   → File upload with drag-drop
│   │   │   ├── HeroSection.tsx     → Landing hero
│   │   │   ├── Sidebar.tsx         → Navigation
│   │   │   └── ui/                 → Shadcn UI components
│   │   └── services/api.ts         → Axios API client
│   └── public/
│
└── notebooks/        ✅ Jupyter notebooks for experimentation
    ├── 2D/          → 6 notebooks (preprocessing → inference)
    └── 3D/          → 4 notebooks + training artifacts
```

### 1.2 File Responsibility Mapping

| **Responsibility** | **Files** | **Status** |
|-------------------|-----------|------------|
| **Data Loading** | `dataset_3d.py`, notebooks | ✅ Comprehensive |
| **Preprocessing** | `preprocess_3d.py`, `utils.py` (2D) | ✅ Advanced (skull stripping, bias correction) |
| **Augmentation** | `utils.py` (Albumentations), `dataset_3d.py` | ✅ Medical imaging-aware |
| **Model Architecture** | `model.py`, `model_3d.py` | ✅ Research-grade (Bayesian, attention) |
| **Training Loop** | `train.py`, `train_3d.py` | ✅ Production-ready |
| **Evaluation** | `metrics_3d.py`, `utils.py` (ECE) | ✅ Comprehensive |
| **Inference** | `inference.py`, `inference_3d.py` | ✅ Advanced (MC Dropout, TTA) |
| **Visualization** | `visualize_3d.py`, `inference.py` (Grad-CAM++) | ✅ Medical-grade |

### 1.3 Redundancy Detection

| **Category** | **Issue** | **Impact** |
|--------------|-----------|------------|
| ⚠️ **Config Duplication** | Hardcoded params in train scripts vs `Config` dataclass | MEDIUM - Risk of inconsistency |
| ⚠️ **Utility Overlap** | `utils.py` (2D) vs `utils_3d.py` | LOW - Minor code duplication |
| ❌ **Model Export** | No unified model export script | HIGH - Deployment friction |
| ⚠️ **API Incomplete** | 3D prediction route is stub (`"under construction"`) | HIGH - Feature gap |

---

## 2. DATA PIPELINE ANALYSIS

### 2.1 Data Flow Diagram

```
┌─────────────────────────────────────────────────────┐
│                RAW IMAGE INPUT                       │
└───────────────────┬─────────────────────────────────┘
                    │
        ┌───────────┴────────────┐
        │                        │
    2D Path                  3D Path
        │                        │
        ▼                        ▼
┌────────────────┐      ┌──────────────────────┐
│ 2D Preprocessing│      │ 3D Preprocessing     │
│ - cv2.imread    │      │ - nibabel.load       │
│ - cv2.resize    │      │ - Skull stripping    │
│ - /255.0        │      │ - Bias correction    │
│ - ImageNet norm │      │ - Z-score norm       │
│   (μ=0.485...)  │      │ - Resampling         │
└────────┬───────┘      └──────────┬───────────┘
         │                         │
         ▼                         ▼
┌────────────────┐      ┌──────────────────────┐
│ Augmentation   │      │ Augmentation         │
│ - Elastic      │      │ - Rotation           │
│ - Rotate ±15°  │      │ - Elastic            │
│ - Brightness   │      │ - Gaussian noise     │
│ - GaussNoise   │      │ - Flip               │
└────────┬───────┘      └──────────┬───────────┘
         │                         │
         ▼                         ▼
┌────────────────┐      ┌──────────────────────┐
│ Model Input    │      │ Model Input          │
│ (B, 3, 224, 224)│     │ (B, 4, 128,128,128) │
└────────────────┘      └──────────────────────┘
```

### 2.2 Image Format & Preprocessing

| **Aspect** | **2D Path** | **3D Path** |
|------------|-------------|-------------|
| **Input Format** | PNG, JPG, JPEG | NIfTI (.nii.gz) |
| **Loading Library** | OpenCV (`cv2.imread`) | Nibabel |
| **Color Space** | RGB (converted from BGR) | N/A (grayscale intensity) |
| **Resizing** | `cv2.resize(224, 224)` | `zoom` or `resize` to 128³ |
| **Normalization** | ImageNet stats (μ=[0.485, 0.456, 0.406], σ=[0.229, 0.224, 0.225]) | Z-score per modality |
| **Data Type** | `float32`, range [0,1] then standardized | `float32`, standardized |
| **Modalities** | Single RGB image | 4 channels (T1, T1CE, T2, FLAIR) |

### 2.3 Data Split & Leakage Risk Assessment

**2D Path:**
- ✅ **Training data**: `data/processed/X_train.npy`, `y_train.npy`
- ✅ **Validation data**: `X_val.npy`, `y_val.npy`
- ❌ **Test data**: NOT FOUND - No separate test set
- ⚠️ **Risk**: Medium - Validation metrics may not reflect true generalization

**3D Path:**
- ✅ **Split Logic**: Dataset class supports `split="train"/"val"/"test"`
- ⚠️ **Split Implementation**: Relies on directory structure (`data_dir/{split}/`)
- 🔍 **Validation**: `_validate_cases()` checks modality completeness
- ❌ **Patient-Level Split**: No explicit check for patient leakage across splits

**Data Leakage Risks:**
1. 🔴 **HIGH**: No evidence of patient-level stratification in 2D split
2. 🟡 **MEDIUM**: Augmentation applied to both train/val in notebooks (if misused)
3. 🔴 **HIGH**: Test set normalization may leak train statistics if not careful

---

## 3. MODEL ARCHITECTURE ANALYSIS

### 3.1 2D Classification Architecture: **TumorNet34Bayes**

```
INPUT: (B, 3, 224, 224)
    │
    ▼
┌──────────────────────────────────────────┐
│ STEM: VBConv2d(7x7, k=64) → BN → ReLU   │  ← Bayesian Conv
│       MaxPool(3x3, stride=2)            │
└──────────────────────────────────────────┘
    │
    ├─→ Layer1 (ResNet34 BasicBlock × 3) → (B, 64, 56, 56)
    │
    ├─→ Layer2 (BasicBlock × 4) → (B, 128, 28, 28)
    │   └→ SpatialMHAttention(heads=4)
    │
    ├─→ Layer3 (BasicBlock × 6) → (B, 256, 14, 14)
    │   └→ Last conv replaced with VBConv2d  ← Bayesian
    │   └→ SpatialMHAttention(heads=4)
    │
    ├─→ Layer4 (BasicBlock × 3) → (B, 512, 7, 7)
    │   └→ Last conv replaced with VBConv2d  ← Bayesian
    │   └→ SpatialMHAttention(heads=4)
    │
    └─→ CrossScaleFusion(Layer2, Layer3, Layer4)
        └→ Learned weighted sum → (B, 256, 28, 28)
        └→ SpatialMHAttention → (B, 256, 28, 28)
            │
            ├─→ AdaptiveAvgPool → (B, 256, 1, 1)
            ├─→ AdaptiveMaxPool → (B, 256, 1, 1)
            └─→ Concat → (B, 512)
                │
                ├─→ Classifier: Linear(512→256→128→1) + Dropout(0.4)
                │   └→ OUTPUT: logits (B, 1)
                │
                └─→ Aleatoric Head: Linear(512→128→1) + Tanh
                    └→ OUTPUT: log_variance (B, 1)
```

**Key Features:**
- **Backbone**: ResNet34 (pretrained on ImageNet)
- **Bayesian Layers**: 3 VBConv2d layers (stem, layer3, layer4) with KL divergence tracking
- **Attention**: Spatial multi-head attention after layers 2/3/4 with sinusoidal positional encoding
- **Cross-Scale Fusion**: Learnable weighted combination of multi-scale features
- **Uncertainty**: Dual-head (epistemic via MC Dropout + aleatoric via log-variance prediction)
- **Output**: Binary classification (tumor/no-tumor)

### 3.2 3D Segmentation Architecture: **UNet3D**

```
INPUT: (B, 4, 128, 128, 128)  # T1, T1CE, T2, FLAIR
    │
    ▼
┌────────────────────────────────────────────┐
│ Input ConvBlock: Conv3D → InstanceNorm3D  │
│                  → LeakyReLU → Dropout     │
└──────────────┬─────────────────────────────┘
               │
        ┌──────┴──────────────────────────────┐
        │   ENCODER (Downsampling Path)       │
        ├─────────────────────────────────────┤
        │ Level 1: (4→32)   Skip1             │
        │ Level 2: (32→64)  Skip2  MaxPool3D  │
        │ Level 3: (64→128) Skip3  MaxPool3D  │
        │ Level 4: (128→256) Skip4 MaxPool3D  │
        │ Bottleneck: (256→512)                │
        └──────────────────┬──────────────────┘
                           │
        ┌──────────────────┴──────────────────┐
        │   DECODER (Upsampling Path)         │
        ├─────────────────────────────────────┤
        │ Level 4: Upsample → Concat(Skip4)   │
        │          → ConvBlock (512→256)      │
        │ Level 3: Upsample → Concat(Skip3)   │
        │          → ConvBlock (256→128)      │
        │ Level 2: Upsample → Concat(Skip2)   │
        │          → ConvBlock (128→64)       │
        │ Level 1: Upsample → Concat(Skip1)   │
        │          → ConvBlock (64→32)        │
        └──────────────────┬──────────────────┘
                           │
                           ▼
                    Conv3D(1x1x1)
                           │
                OUTPUT: (B, 1, 128, 128, 128)
```

**Key Features:**
- **Architecture**: Classic U-Net with configurable depth (default 4 levels)
- **Normalization**: InstanceNorm3D (stable for medical imaging)
- **Attention**: Optional Squeeze-Excite modules
- **Memory Efficient**: Base filters = 32 (tuned for RTX 4060)
- **Output**: Binary segmentation mask (tumor/no-tumor voxels)

### 3.3 Classification Type & Output Configuration

| **Aspect** | **2D Model** | **3D Model** |
|------------|--------------|--------------|
| **Task** | Binary classification | Binary segmentation |
| **Output Channels** | 1 | 1 |
| **Activation** | Sigmoid (applied in loss/inference) | Sigmoid (applied in loss) |
| **Loss Function** | Focal Loss (α=1.0, γ=2.0) + Aleatoric term + KL | Dice + Focal (combo loss) |
| **Compatibility** | ✅ BCEWithLogitsLoss → Sigmoid → Prob | ✅ BCEWithLogitsLoss for focal |

### 3.4 Loss Function Analysis

**2D Model Loss:**
```python
# Focal Loss
fl = focal(logits, yb)  # BCEWithLogitsLoss with focal weighting

# Aleatoric Uncertainty Term
s = exp(-logvar)
loss = s * fl + logvar.mean()  # Learned uncertainty weighting

# KL Divergence (Bayesian Layers)
loss += kl_scale * kl_total  # kl_scale=1e-5
```
✅ **Verdict**: Theoretically sound, penalizes high uncertainty + wrong predictions

**3D Model Loss:**
```python
# Combo Loss
dice_loss = DiceLoss(smooth=1e-5)(pred, target)
focal_loss = FocalLoss(α=1.0, γ=2.0)(pred, target)
loss = 0.7 * dice_loss + 0.3 * focal_loss
```
✅ **Verdict**: Standard medical segmentation loss, balanced for class imbalance

---

## 4. TRAINING LOGIC ANALYSIS

### 4.1 Optimizer & Scheduler Configuration

| **Component** | **2D Model** | **3D Model** |
|---------------|--------------|--------------|
| **Optimizer** | AdamW | AdamW (default) / Adam / SGD |
| **Learning Rate** | 1e-4 | 1e-4 (configurable) |
| **Weight Decay** | 1e-4 | 1e-5 |
| **Scheduler** | CosineAnnealingWarmRestarts(T_0=5, T_mult=2) | CosineAnnealingLR / OneCycleLR / ReduceLROnPlateau |
| **LR Warmup** | ❌ Not implemented | ✅ Implicit in OneCycleLR |

### 4.2 Training Configuration

| **Hyperparameter** | **2D Model** | **3D Model** |
|--------------------|--------------|--------------|
| **Batch Size** | 16 | 2 (GPU memory constrained) |
| **Epochs** | 20 (default) | 200 (default) |
| **Early Stopping** | ✅ Patience=6, AUC-based | ✅ Patience=20, Dice-based |
| **Checkpointing** | ✅ Best model saved | ✅ Best + last checkpoint |
| **Mixed Precision** | ✅ AMP (`autocast + GradScaler`) | ✅ AMP (optional) |
| **Gradient Clipping** | ❌ Not implemented | ✅ Configurable |

### 4.3 Reproducibility Measures

✅ **Implemented:**
- `set_seed(42)` in both 2D and 3D training
- Seeds `random`, `numpy`, `torch`, `torch.cuda`
- `torch.backends.cudnn.deterministic = False` (⚠️ non-deterministic for speed)
- `torch.backends.cudnn.benchmark = True` (⚠️ non-deterministic)

⚠️ **Gaps:**
- No `PYTHONHASHSEED` control
- No `torch.use_deterministic_algorithms(True)`
- Non-deterministic mode prioritized for speed over reproducibility

### 4.4 GPU Handling

✅ **Device Detection:**
```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

✅ **Mixed Precision:**
- 2D: `GradScaler(enabled=use_amp)`
- 3D: `autocast(enabled=config.mixed_precision)`

⚠️ **Multi-GPU:** No DataParallel/DistributedDataParallel implementation

---

## 5. EVALUATION METRICS ANALYSIS

### 5.1 2D Model Metrics

**Training Metrics:**
- ✅ Validation AUC (ROC-AUC)
- ✅ Train/Val loss tracking
- ❌ Accuracy, Precision, Recall, F1 NOT logged during training

**Available Utility Functions:**
```python
compute_metrics(labels, probs, threshold=0.5)
  → acc, prec, rec, f1, auc

ece_score(probs, labels, n_bins=15)  # Expected Calibration Error
```

### 5.2 3D Model Metrics

**Implemented in `metrics_3d.py`:**
- ✅ **Dice Coefficient**
- ✅ **IoU (Jaccard Index)**
- ✅ **Hausdorff Distance** (95th percentile)
- ✅ **Average Surface Distance**
- ✅ **Sensitivity, Specificity, Precision**
- ✅ **Multi-class metrics** (Whole Tumor, Core, Enhancing)

### 5.3 Class Imbalance Handling

**2D Model:**
- ✅ Focal Loss (down-weights easy examples, up-weights hard negatives)
- ❌ No class weights in loss
- ⚠️ No mention of class distribution in dataset

**3D Model:**
- ✅ Dice Loss (inherently handles imbalance by normalizing by class size)
- ✅ Focal Loss component
- ✅ Optional class weights in `Config`

### 5.4 Metric Correctness Verification

✅ **2D Metrics**: Standard sklearn implementations (trusted)  
✅ **3D Metrics**: Custom implementations with proper handling of:
- Edge cases (empty predictions/GT)
- Smooth factors (ε=1e-5 to avoid division by zero)
- Surface distance computed via Euclidean distance transform

---

## 6. VISUALIZATION & EXPLAINABILITY

### 6.1 2D Model Explainability

**Grad-CAM++ Implementation:**
```python
class GradCAMpp:
    - Targets: layer4 (final ResNet stage)
    - Alpha calculation: α = ∂²y/∂A² / (2·∂²y/∂A² + Σ(A·∂³y/∂A³))
    - Weight: w = ReLU(α · ReLU(∂y/∂A))
    - CAM: Σ(w · A)
```
✅ **Verdict**: Research-grade implementation, captures fine-grained localization

**Output Type:**
- `logits` → float (pre-sigmoid)
- `torch.sigmoid(logits)` → probability [0,1]

### 6.2 3D Model Visualization

**Available Tools:** (`visualize_3d.py`)
- ✅ Multi-planar slice viewer (axial/sagittal/coronal)
- ✅ Interactive matplotlib slider widget
- ✅ 3D surface rendering (via Plotly)
- ✅ Overlay visualization (mask on volume with transparency)
- ✅ Uncertainty heatmaps

**Inference Uncertainty:**
- ✅ MC Dropout (20 forward passes)
- ✅ Test-Time Augmentation (TTA)
- ✅ Epistemic + Aleatoric decomposition

---

## 7. WEAKNESS DETECTION

### 7.1 Architectural Weaknesses

| **Issue** | **Severity** | **Impact** |
|-----------|--------------|------------|
| **2D Model Overfitting to ImageNet Features** | 🟡 MEDIUM | ResNet34 pretrained weights may bias texture patterns over shape |
| **Hardcoded Image Size (224×224)** | 🟡 MEDIUM | No multi-scale inference capability |
| **3D Model Memory Bottleneck** | 🔴 HIGH | Batch size=2 limits training stability and batch norm effectiveness |
| **No Model Ensemble** | 🟡 MEDIUM | Single model predictions lack robustness |
| **Attention Mechanism Underutilized** | 🟢 LOW | Attention weights not visualized or analyzed |

### 7.2 Overfitting Risks

**2D Model:**
- 🔴 **HIGH RISK**: No test set reported
- 🟡 **MEDIUM**: Early stopping patience=6 may be too short
- ✅ **MITIGATED**: Dropout (0.4), data augmentation, L2 regularization

**3D Model:**
- 🟡 **MEDIUM RISK**: Very deep network (4 levels) with limited data
- ✅ **MITIGATED**: InstanceNorm, Dropout, early stopping (patience=20)

### 7.3 Scalability Limitations

**Inference:**
- ❌ No batch inference optimization (processes one image at a time in API)
- ❌ No model quantization or ONNX export for 2D model
- ⚠️ MC Dropout requires 20 forward passes (slow)

**Training:**
- ❌ No multi-GPU support
- ⚠️ 3D model requires 128³ volume → limits resolution

### 7.4 Missing Medical AI Best Practices

| **Practice** | **Status** | **Recommendation** |
|--------------|------------|-------------------|
| **Calibration Analysis** | ⚠️ ECE implemented but not used | Run temperature scaling post-training |
| **Uncertainty Thresholding** | ❌ Not implemented | Flag high-uncertainty cases for manual review |
| **External Validation** | ❌ No cross-dataset testing | Test on BraTS 2020/2021/2023 |
| **Clinical Metrics** | ❌ No sensitivity/specificity reporting | Add confusion matrix analysis |
| **Failure Mode Analysis** | ❌ Not documented | Analyze false positives/negatives |
| **Model Cards** | ❌ No model documentation | Document training data, performance, limitations |

---

## 8. CODE QUALITY ASSESSMENT

### 8.1 Code Structure

**Strengths:**
- ✅ Modular separation of concerns (model/train/inference/utils)
- ✅ Type hints in 3D code (`typing` module)
- ✅ Dataclasses for configuration
- ✅ Docstrings in 3D code

**Weaknesses:**
- ⚠️ 2D code lacks docstrings and type hints
- ⚠️ No unit tests
- ⚠️ Magic numbers scattered (e.g., `kl_scale=1e-5`, `dropout_p=0.4`)

### 8.2 Code Duplication

**Duplicated Logic:**
1. Image normalization (2D: inline in inference, 3D: in preprocess_3d)
2. Device detection (repeated in multiple files)
3. Checkpoint saving boilerplate

### 8.3 Refactoring Opportunities

**Priority Refactors:**
1. 🔴 **HIGH**: Extract config to YAML/JSON files (remove hardcoded hyperparams)
2. 🟡 **MEDIUM**: Create unified `data_loader.py` for both 2D and 3D
3. 🟡 **MEDIUM**: Abstract inference pipeline (unify 2D/3D inference interface)
4. 🟢 **LOW**: DRY principle for checkpoint loading/saving

---

## 9. TRAINING PIPELINE DIAGRAM

```mermaid
graph TB
    A[Raw Data] --> B{Data Pipeline}
    B -->|2D| C1[Load Images<br/>cv2.imread]
    B -->|3D| C2[Load NIfTI<br/>nibabel.load]
    
    C1 --> D1[Preprocess<br/>Resize 224x224<br/>ImageNet Norm]
    C2 --> D2[Preprocess<br/>Skull Strip<br/>Bias Correction<br/>Z-score Norm]
    
    D1 --> E1[Augmentation<br/>Elastic, Rotate<br/>Brightness, Noise]
    D2 --> E2[Augmentation<br/>Rotate, Elastic<br/>Gaussian, Flip]
    
    E1 --> F1[TumorNet34Bayes<br/>ResNet34 + Bayesian<br/>+ Attention]
    E2 --> F2[UNet3D<br/>Encoder-Decoder<br/>Skip Connections]
    
    F1 --> G1[Loss<br/>Focal + Aleatoric<br/>+ KL Divergence]
    F2 --> G2[Loss<br/>Dice + Focal<br/>Combo Loss]
    
    G1 --> H1[Optimizer<br/>AdamW<br/>LR=1e-4]
    G2 --> H2[Optimizer<br/>AdamW<br/>LR=1e-4]
    
    H1 --> I1[Scheduler<br/>CosineAnnealingWarmRestarts]
    H2 --> I2[Scheduler<br/>OneCycleLR/<br/>CosineAnnealing]
    
    I1 --> J1[Early Stopping<br/>Patience=6<br/>AUC-based]
    I2 --> J2[Early Stopping<br/>Patience=20<br/>Dice-based]
    
    J1 --> K1[Checkpoint<br/>Best Model]
    J2 --> K2[Checkpoint<br/>Best + Last]
    
    K1 --> L1[Inference<br/>MC Dropout<br/>Grad-CAM++]
    K2 --> L2[Inference<br/>TTA<br/>Sliding Window]
    
    L1 --> M1[2D Output<br/>Prob + Uncertainty<br/>+ CAM]
    L2 --> M2[3D Output<br/>Segmentation Mask<br/>+ Metrics]
    
    M1 --> N[Backend API<br/>FastAPI + JWT]
    M2 --> N
    
    N --> O[Frontend<br/>React + TypeScript]
    
    O --> P[User Interface<br/>Upload + Visualize]
    
    style F1 fill:#e1f5ff
    style F2 fill:#e1f5ff
    style N fill:#ffe1f5
    style O fill:#f5ffe1
```

---

## 10. PRIORITIZED IMPROVEMENT LIST

### 🔴 CRITICAL (Block Production Deployment)

1. **Implement 3D Prediction API Endpoint** (currently stub)
   - Priority: P0
   - Effort: High (2-3 days)
   - Impact: Blocks 3D model deployment
   
2. **Add Test Set Evaluation**
   - Priority: P0
   - Effort: Low (1 day)
   - Impact: Required for credibility
   
3. **Fix Data Leakage Risk**
   - Priority: P0
   - Effort: Medium (1-2 days)
   - Impact: Invalid performance metrics
   
4. **Model Export to ONNX**
   - Priority: P0
   - Effort: Medium (1-2 days)
   - Impact: API currently expects ONNX but only has placeholder

### 🟡 HIGH (Improve Robustness)

5. **Temperature Scaling for Calibration**
   - Priority: P1
   - Effort: Low (1 day)
   - Impact: Improve confidence reliability
   
6. **Multi-GPU Training Support**
   - Priority: P1
   - Effort: Medium (2-3 days)
   - Impact: Reduce 3D training time 4-8x
   
7. **Uncertainty-Based Routing**
   - Priority: P1
   - Effort: Medium (2 days)
   - Impact: Flag uncertain cases for radiologist review
   
8. **External Validation (BraTS 2020/2021)**
   - Priority: P1
   - Effort: High (1 week)
   - Impact: Prove generalization

### 🟢 MEDIUM (Quality of Life)

9. **Configuration Management (YAML/JSON)**
   - Priority: P2
   - Effort: Low (1 day)
   - Impact: Easier hyperparameter tuning
   
10. **Unit Tests (Pytest)**
    - Priority: P2
    - Effort: High (1 week)
    - Impact: Catch bugs early
    
11. **Model Cards & Documentation**
    - Priority: P2
    - Effort: Medium (2-3 days)
    - Impact: Transparency and reproducibility
    
12. **Batch Inference Optimization**
    - Priority: P2
    - Effort: Medium (2 days)
    - Impact: 10x speedup for bulk predictions

### 🔵 LOW (Nice to Have)

13. **Attention Visualization**
14. **Model Ensemble**
15. **Multi-Scale Inference (2D)**
16. **Progressive Resizing Training**

---

## 11. RISK ASSESSMENT

### Technical Risks

| **Risk** | **Probability** | **Impact** | **Mitigation** |
|----------|----------------|-----------|----------------|
| **Model Overfitting** | 🟡 Medium | 🔴 High | Add test set, cross-validation |
| **API Downtime (Missing 3D Route)** | 🔴 High | 🔴 High | Implement 3D inference ASAP |
| **ONNX Compatibility Issues** | 🟡 Medium | 🟡 Medium | Export and test PyTorch → ONNX |
| **GPU Memory OOM (3D)** | 🟡 Medium | 🟡 Medium | Implement gradient checkpointing |
| **False Positive Rate** | 🟡 Medium | 🔴 High | Add uncertainty thresholding |

### Deployment Risks

| **Risk** | **Probability** | **Impact** | **Mitigation** |
|----------|----------------|-----------|----------------|
| **No CI/CD Pipeline** | 🔴 High | 🟡 Medium | Set up GitHub Actions |
| **No Database Migrations** | 🟡 Medium | 🟡 Medium | Use Alembic properly |
| **Hardcoded Model Paths** | 🔴 High | 🟡 Medium | Environment variables |
| **No Health Checks** | 🔴 High | 🟢 Low | Add `/health` endpoint |
| **CORS Wide Open** | 🔴 High | 🔴 High | Restrict `allow_origins=["*"]` |

---

## 12. FINAL VERDICT

### What's Excellent ✅

1. **Advanced ML Techniques**: Bayesian neural networks, MC Dropout, Grad-CAM++ are research-grade
2. **Comprehensive 3D Pipeline**: Preprocessing, training, inference, postprocessing are production-quality
3. **Medical Imaging Awareness**: Proper handling of NIfTI, multi-modal fusion, medical metrics
4. **Modular Architecture**: Clean separation of concerns, reusable components
5. **Mixed Precision Training**: Optimized for modern GPUs

### What's Missing ❌

1. **Production Readiness**: 3D API not implemented, no model versioning, no monitoring
2. **Testing & Validation**: No unit tests, no test set results, no external validation
3. **Documentation**: README is empty, no model cards, no deployment guide
4. **Security**: Wide-open CORS, JWT secret in code, no rate limiting
5. **Reproducibility**: Non-deterministic mode, no seed control in notebooks

### Architecture Maturity Score

| **Category** | **Score** | **Notes** |
|--------------|-----------|-----------|
| **Model Quality** | 8.5/10 | Advanced techniques, well-implemented |
| **Code Quality** | 6.5/10 | 3D code excellent, 2D code needs work |
| **Data Pipeline** | 7/10 | Good preprocessing, lacks validation |
| **Deployment** | 4/10 | Backend stub, no infrastructure |
| **Documentation** | 3/10 | Code comments only, no README |
| **Testing** | 2/10 | No automated tests |
| **Security** | 3/10 | Basic JWT, needs hardening |
| **Overall** | **6/10** | Research-grade ML in alpha-stage product |

---

## 13. IMMEDIATE NEXT STEPS (Next 2 Weeks)

**Week 1:**
1. Implement 3D prediction API endpoint (3 days)
2. Export 2D model to ONNX (1 day)
3. Create test set and evaluate both models (2 days)

**Week 2:**
1. Fix data leakage (verify patient-level split) (2 days)
2. Add temperature scaling calibration (1 day)
3. Write comprehensive README with deployment instructions (2 days)

---

**End of Audit Report**

This architecture has the foundation of a world-class brain tumor detection system, but requires critical deployment work before production use. The ML components are publication-worthy, but the engineering infrastructure needs maturation.

