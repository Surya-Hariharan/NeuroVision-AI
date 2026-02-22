# NeuroVision AI: Slice-Level Brain Tumor Detection

A research-grade deep learning framework for 2D slice-level brain tumor detection using BraTS 2021 MRI data with patient-level data splitting and reproducible preprocessing.

---

## 1. Project Overview

### Task Definition

**Objective**: Binary classification of 2D MRI slices as tumor-present (positive) or tumor-absent (negative).

**Clinical Context**: Brain tumor detection from multi-modal MRI scans is critical for diagnosis, treatment planning, and monitoring. This project addresses the slice-level detection problem using FLAIR (Fluid-Attenuated Inversion Recovery) sequences from the BraTS 2021 dataset.

**Key Design Choices**:
- **Slice-level classification** rather than volumetric segmentation enables faster inference and simpler model architectures
- **Patient-level splits** prevent data leakage and ensure generalization to unseen patients
- **Pseudo-3D input** (3-slice stacking) preserves spatial context while maintaining 2D architectural efficiency

### Dataset

**Source**: BraTS 2021 (Brain Tumor Segmentation Challenge 2021)
- **Modality**: FLAIR sequences (240×240×155 volumes)
- **Ground Truth**: Voxel-level segmentation masks
- **Patient Count**: Varies by split (details in preprocessing logs)
- **Class Labels**: Derived from Tumor Area Ratio (TAR) per slice

### Scientific Motivation

Medical AI systems must provide reliable uncertainty estimates alongside predictions. This project serves as a foundation for:
1. **Reproducible baseline** establishment using standard architectures (ResNet34)
2. **Future uncertainty quantification** via Bayesian deep learning
3. **Calibration analysis** to ensure trustworthy confidence scores
4. **Clinical deployment readiness** through rigorous validation protocols

---

## 2. Data Engineering Pipeline

### 2.1 Dataset Structure

**Raw Data Organization**:
```
data/
├── BraTS2021_Training_Data/
│   ├── BraTS2021_00001/
│   │   ├── BraTS2021_00001_flair.nii.gz
│   │   └── BraTS2021_00001_seg.nii.gz
│   ├── BraTS2021_00002/
│   └── ...
```

Each patient folder contains:
- **FLAIR volume**: T2-weighted MRI with CSF suppression (shape: 240×240×155)
- **Segmentation mask**: Voxel-level tumor labels (same shape)

### 2.2 Patient-Level Splitting Strategy

**Split Ratios**:
- Training: 60%
- Validation: 20%
- Test: 20%

**Critical Design Decision**: Patient-level splitting ensures no slices from the same patient appear in multiple splits, preventing:
- **Data leakage**: Model would memorize patient-specific patterns
- **Overoptimistic metrics**: Validation performance would not reflect real-world generalization
- **Invalid clinical translation**: Unseen patients represent the true deployment scenario

**Implementation**: Random stratified split with fixed random seed for reproducibility.

### 2.3 Slice Extraction Methodology

#### Z-Score Normalization (Per-Volume)
Each FLAIR volume is independently standardized:
```
normalized_volume = (volume - mean_volume) / std_volume
```
- **Rationale**: Removes inter-scan intensity variations due to scanner calibration differences
- **Scope**: Per-volume (not per-dataset) to preserve biological signal
- **Numerical Stability**: Clipping extreme values to [-5, 5] standard deviations

#### Tumor Area Ratio (TAR) Labeling

**Definition**: Fraction of pixels in a 2D slice that belong to tumor regions.
```
TAR = (number of tumor pixels in slice) / (total pixels in slice)
```

**Thresholding Logic**:
- **Positive (tumor-present)**: TAR ≥ 1%
- **Negative (tumor-absent)**: TAR < 1%

**Rationale**:
- 1% threshold filters peripheral slices with negligible tumor tissue
- Reduces label noise from slices with only a few tumor voxels
- Balances clinical relevance (detectable tumor content) with dataset size

#### Pseudo-3D Slice Stacking

**Method**: Each input consists of 3 consecutive axial slices [i-1, i, i+1]:
- **Center slice**: Target slice with known label
- **Context slices**: Adjacent slices provide spatial context

**Benefits**:
- **2.5D representation**: Retains some volumetric information without 3D convolutions
- **Computational efficiency**: Uses standard 2D CNNs (ResNet34) instead of expensive 3D models
- **Proven approach**: Widely used in medical imaging (e.g., chest X-ray, CT scans)

**Edge Handling**:
- First slice (z=0): Padded with zeros for z=-1 position
- Last slice (z=154): Padded with zeros for z=155 position

### 2.4 Metadata Generation

**Output**: `train.csv`, `val.csv`, `test.csv`

**Schema**:
```
patient_id, slice_idx, flair_path, seg_path, label, tar
```

**Fields**:
- `patient_id`: BraTS patient identifier (e.g., BraTS2021_00001)
- `slice_idx`: Z-axis index (0-154)
- `flair_path`: Absolute path to FLAIR .nii.gz file
- `seg_path`: Absolute path to segmentation .nii.gz file
- `label`: Binary (0=negative, 1=positive)
- `tar`: Continuous Tumor Area Ratio (for analysis)

**Usage**: DataLoader reads these CSVs to load slice triplets on-the-fly during training.

### 2.5 Class Distribution

**Observed Ratios** (approximate):
- **Positive (tumor-present)**: ~35%
- **Negative (tumor-absent)**: ~65%

**Interpretation**:
- Mild class imbalance favoring negatives
- Reflects anatomical reality: Most brain tissue volume is tumor-free
- **Mitigation**: Class-weighted loss function (see Section 3.4)

### 2.6 Reproducibility Guarantees

**Deterministic Pipeline**:
1. **Fixed random seed**: `SEED=42` for all random operations
2. **Patient-level splits**: Saved to disk and version-controlled
3. **Standardized preprocessing**: Z-score normalization per-volume (no dataset-level statistics)
4. **Versioned metadata**: CSV files committed to repository

**Replication Protocol**:
```bash
python preprocess.py --seed 42 --tar_threshold 0.01 --output_dir data/processed/
```

---

## 3. Model Architecture

### 3.1 Backbone: ResNet34

**Architecture**: Standard ResNet34 with ImageNet pre-trained weights
- **Input channels**: 3 (stacked slices treated as RGB)
- **Depth**: 34 convolutional layers
- **Parameters**: ~21.8M trainable parameters

**Justification**:
- **Transfer learning**: ImageNet features generalize to medical imaging
- **Established baseline**: ResNet34 is a standard benchmark in medical AI
- **Computational efficiency**: Suitable for mid-range GPUs (e.g., NVIDIA RTX 4060)

### 3.2 Input Preprocessing

**Shape Transformation**:
```
Raw Input:  [3, 240, 240]  # 3 stacked slices
↓ Resize
Model Input: [3, 224, 224]  # ResNet34 standard input
```

**Normalization**: ImageNet statistics (applied after Z-score normalization)
```python
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

### 3.3 Classification Head

**Modification**: Replace final fully connected layer:
```
Original: Linear(512 → 1000)  # ImageNet classes
Modified: Linear(512 → 1)     # Binary classification
```

**Output**: Single logit (pre-sigmoid) for binary classification
- **Activation**: Sigmoid applied via `BCEWithLogitsLoss` (numerically stable)
- **Interpretation**: σ(logit) ∈ [0, 1] represents tumor probability

### 3.4 Loss Function

**Function**: Class-weighted Binary Cross-Entropy with Logits
```python
BCEWithLogitsLoss(pos_weight=w_pos)
```

**Weight Calculation**:
```
w_pos = n_negative / n_positive ≈ 1.86
```

**Rationale**:
- **Class imbalance correction**: Up-weights minority class (tumor-present)
- **Numerical stability**: Combined sigmoid + BCE avoids precision issues
- **Standard practice**: Widely used in medical imaging classification

### 3.5 Optimization Strategy

**Optimizer**: AdamW
- **Learning rate**: 1e-4
- **Weight decay**: 1e-4 (L2 regularization)
- **Beta parameters**: (0.9, 0.999)

**Scheduler**: CosineAnnealingWarmRestarts
- **T_0**: 5 epochs
- **T_mult**: 2 (period doubling)
- **η_min**: 1e-6

**Rationale**:
- **AdamW**: Decouples weight decay from gradient update (better generalization)
- **Cosine annealing**: Smooth learning rate decay with periodic restarts
- **Warm restarts**: Escapes local minima and improves convergence

---

## 4. Training Configuration

### 4.1 Hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| **Batch size** | 16 | Fits in 8GB GPU memory |
| **Epochs** | 20 | Early stopping with patience=5 |
| **Learning rate** | 1e-4 | Standard for fine-tuning |
| **Weight decay** | 1e-4 | L2 regularization strength |
| **Mixed precision** | Enabled | AMP (Automatic Mixed Precision) |
| **Gradient clipping** | None | Stable without clipping |
| **Data workers** | 4 | Parallel data loading |

### 4.2 Data Augmentation

**Training Augmentation** (via `albumentations`):
- **ShiftScaleRotate**: Shift ±10%, scale ±10%, rotate ±15°
- **ElasticTransform**: α=1, σ=50
- **GaussNoise**: σ=0.02
- **RandomBrightnessContrast**: ±20%
- **HorizontalFlip**: p=0.5

**Validation/Test**: No augmentation (identity transform)

**Rationale**: Medical imaging-aware augmentations preserve anatomical plausibility.

### 4.3 Hardware

**GPU**: NVIDIA RTX 4060 (8GB VRAM)
- **FP16 training**: Enabled via PyTorch AMP
- **Memory usage**: ~6.5GB during training
- **Training time**: ~2 hours for 20 epochs

**CPU**: Ryzen 5/7 series
- **Data loading**: 4 parallel workers
- **Preprocessing**: On-the-fly slice extraction

### 4.4 Checkpointing Strategy

**Saved Artifacts**:
1. **Best model**: Highest validation AUC
2. **Last model**: Final epoch weights
3. **Training history**: Loss curves, metrics (JSON)
4. **Configuration**: Hyperparameters, random seed (YAML)

**Storage**:
```
experiments/
└── exp_YYYYMMDD_HHMMSS/
    ├── best_model.pth
    ├── last_model.pth
    ├── config.yaml
    └── history.json
```

---

## 5. Evaluation Metrics

### 5.1 Primary Metrics

#### Area Under ROC Curve (AUC-ROC)
- **Range**: [0, 1] (1 = perfect classifier)
- **Interpretation**: Probability that model ranks random positive higher than random negative
- **Advantages**: Threshold-agnostic, robust to class imbalance
- **Clinical Relevance**: Reflects discriminative ability across all operating points

#### F1-Score
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
- **Range**: [0, 1] (1 = perfect precision and recall)
- **Threshold**: 0.5 (default decision boundary)
- **Advantages**: Balances false positives and false negatives
- **Limitation**: Requires threshold selection (less informative than AUC)

### 5.2 Secondary Metrics

**Computed but not primary objectives**:
- **Accuracy**: (TP + TN) / Total
  - **Limitation**: Misleading with class imbalance (negatives dominate)
- **Precision**: TP / (TP + FP)
  - **Clinical meaning**: Of predicted tumors, how many are correct?
- **Recall (Sensitivity)**: TP / (TP + FN)
  - **Clinical meaning**: Of true tumors, how many are detected?
- **Specificity**: TN / (TN + FP)
  - **Clinical meaning**: Of true negatives, how many are correctly identified?

### 5.3 Planned Calibration Metrics

**Not yet implemented** (future work):

#### Expected Calibration Error (ECE)
```
ECE = Σ (n_b / N) × |acc_b - conf_b|
```
- **Purpose**: Measures alignment between predicted probabilities and actual accuracy
- **Interpretation**: Low ECE → well-calibrated (predicted 0.8 → 80% correct)

#### Brier Score
```
Brier = (1/N) Σ (p_i - y_i)²
```
- **Purpose**: Measures calibration quality (lower is better)
- **Range**: [0, 1] (0 = perfect calibration)

**Clinical Importance**: Calibrated probabilities enable trustworthy decision-making (e.g., "90% confidence" should mean 90% correct).

### 5.4 Why Accuracy is Insufficient

**Problem**: With 65% negative samples, a model predicting "always negative" achieves 65% accuracy.

**Solution**: Focus on AUC (threshold-agnostic) and F1 (balanced metric).

---

## 6. Current Strengths

### 6.1 Rigor and Reproducibility

✅ **Patient-level splitting**: Prevents data leakage, gold standard in medical ML
✅ **Fixed random seeds**: All experiments are deterministic and reproducible
✅ **Versioned splits**: Train/val/test indices saved to disk
✅ **Standardized preprocessing**: Z-score normalization per-volume (no data leakage)

### 6.2 Clinical Dataset

✅ **BraTS 2021**: Benchmark dataset used in international competitions
✅ **Real-world variability**: Multi-center data with diverse scanners and protocols
✅ **Expert annotations**: High-quality ground truth segmentations

### 6.3 Balanced Class Distribution

✅ **Minority class**: 35% positive samples (clinically realistic)
✅ **Mitigation**: Class-weighted loss function
✅ **Evaluation**: AUC and F1 account for imbalance

### 6.4 Structured Metadata

✅ **CSV format**: Easy to audit, version-control, and analyze
✅ **TAR column**: Enables threshold sensitivity analysis
✅ **Slice-level tracking**: Full lineage from patient → volume → slice

### 6.5 Computational Efficiency

✅ **2D architecture**: 10x faster than 3D CNNs
✅ **Standard GPU**: Trainable on consumer hardware (8GB VRAM)
✅ **Fast inference**: ~50ms per slice on RTX 4060

---

## 7. Current Limitations

### 7.1 No Uncertainty Quantification

❌ **Issue**: Model outputs point estimates (single probability) without confidence intervals
❌ **Impact**: Cannot identify low-confidence predictions requiring expert review
🔮 **Future Solution**: Bayesian neural networks, Monte Carlo Dropout

### 7.2 No Calibration Analysis

❌ **Issue**: Predicted probabilities may not reflect true confidence
❌ **Impact**: "90% confidence" may not correspond to 90% accuracy
🔮 **Future Solution**: Temperature scaling, ECE evaluation, Platt scaling

### 7.3 No External Validation

❌ **Issue**: Only tested on BraTS 2021 (single dataset)
❌ **Impact**: Generalization to other scanners/institutions unknown
🔮 **Future Solution**: Test on BraTS 2020, 2018, or external hospital data

### 7.4 Peripheral Slice Bias

❌ **Issue**: Top/bottom slices (z=0, z=154) have lower tumor prevalence
❌ **Impact**: Model may learn slice-position artifacts
🔮 **Future Solution**: Slice position encoding, stratified sampling

### 7.5 No Attention Mechanisms

❌ **Issue**: Standard ResNet lacks spatial attention
❌ **Impact**: Model cannot focus on tumor-relevant regions
🔮 **Future Solution**: Cross-scale attention, Grad-CAM++ for interpretability

### 7.6 No Multi-Modal Fusion

❌ **Issue**: Only uses FLAIR (ignores T1, T1CE, T2)
❌ **Impact**: Loses complementary information from other MRI sequences
🔮 **Future Solution**: Multi-input architecture with modality fusion

---

## 8. Future Roadmap

### Phase 1: Uncertainty Quantification (Q2 2026)

**Bayesian Neural Networks**:
- Replace deterministic convolutions with variational Bayesian layers
- Estimate epistemic uncertainty (model uncertainty)
- Estimate aleatoric uncertainty (data uncertainty)

**Monte Carlo Dropout**:
- Enable dropout at inference time
- Perform 20-50 forward passes per input
- Compute mean prediction + uncertainty quantiles

**Expected Outcome**: Model outputs (prediction, epistemic, aleatoric) for each slice.

### Phase 2: Attention and Interpretability (Q3 2026)

**Cross-Scale Attention**:
- Fuse multi-resolution features (Layer2, Layer3, Layer4)
- Learn spatial attention weights
- Improve feature discriminability

**Grad-CAM++**:
- Generate pixel-level attention maps
- Visualize "where" model focuses
- Enable clinical interpretability

**Expected Outcome**: Visual heatmaps showing tumor-relevant regions.

### Phase 3: Calibration Analysis (Q3 2026)

**Temperature Scaling**:
- Post-hoc calibration on validation set
- Single parameter T optimized to minimize ECE
- No retraining required

**Evaluation Metrics**:
- Expected Calibration Error (ECE)
- Maximum Calibration Error (MCE)
- Brier Score
- Reliability diagrams

**Expected Outcome**: Well-calibrated probabilities suitable for clinical decision support.

### Phase 4: Robustness Testing (Q4 2026)

**Noise Injection**:
- Gaussian noise (SNR degradation)
- Salt-and-pepper noise (artifact simulation)
- Motion blur (patient movement)

**Out-of-Distribution Detection**:
- Test on BraTS 2020, 2018
- Evaluate uncertainty on OOD samples
- Benchmark vs. Mahalanobis distance

**Expected Outcome**: Quantified robustness to imaging artifacts.

### Phase 5: Deployment (Q1 2027)

**Cloud Deployment**:
- **Platform**: Azure Machine Learning
- **Inference API**: FastAPI REST endpoint
- **Monitoring**: Azure Application Insights

**Model Format**:
- Export to ONNX for cross-platform compatibility
- Optimize for CPU inference (low-latency)
- Containerize with Docker

**Expected Outcome**: Production-ready API with <200ms latency.

---

## 9. Repository Structure

```
NeuroVision-AI/
├── data/
│   ├── BraTS2021_Training_Data/   # Raw FLAIR + segmentation
│   ├── processed/
│   │   ├── train.csv              # Patient-level split
│   │   ├── val.csv
│   │   └── test.csv
│
├── src/
│   ├── preprocessing/
│   │   ├── patient_split.py       # Train/val/test split
│   │   ├── slice_extraction.py    # TAR labeling + stacking
│   │   └── normalization.py       # Z-score per-volume
│   │
│   ├── data/
│   │   ├── dataset.py             # PyTorch Dataset (slice loader)
│   │   └── augmentation.py        # Albumentations pipeline
│   │
│   ├── models/
│   │   └── resnet34.py            # Modified ResNet34 classifier
│   │
│   ├── training/
│   │   ├── trainer.py             # Training loop
│   │   └── losses.py              # Class-weighted BCE
│   │
│   └── evaluation/
│       └── metrics.py             # AUC, F1, sensitivity, specificity
│
├── experiments/                    # Checkpoints + logs
├── notebooks/                      # Jupyter notebooks (EDA)
├── configs/                        # YAML training configs
├── requirements.txt
└── README.md
```

---

## 10. Installation and Usage

### Dependencies

```bash
pip install -r requirements.txt
```

**Key Libraries**:
- PyTorch 2.0+
- torchvision
- nibabel (NIfTI loading)
- albumentations (augmentation)
- scikit-learn (metrics)
- pandas, numpy

### Training

```bash
python train.py --config configs/baseline.yaml
```

**Configuration** (`configs/baseline.yaml`):
```yaml
experiment_name: resnet34_baseline
seed: 42
batch_size: 16
learning_rate: 1e-4
epochs: 20
```

### Evaluation

```bash
python evaluate.py --checkpoint experiments/exp_20260222/best_model.pth --split test
```

**Output**:
```
Test AUC: 0.XXX
Test F1:  0.XXX
Sensitivity: 0.XXX
Specificity: 0.XXX
```

---

## 11. Citation

If you use this code or methodology, please cite:

```bibtex
@software{neurovision_ai_2026,
  title={NeuroVision AI: Slice-Level Brain Tumor Detection with Patient-Level Splitting},
  author={Surya Hariharan},
  year={2026},
  url={https://github.com/Surya-Hariharan/NeuroVision-AI}
}
```

**BraTS 2021 Dataset**:
```bibtex
@article{brats2021,
  title={The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification},
  author={Baid, Ujjwal and Ghodasara, Satyam and Mohan, Suyash and others},
  journal={arXiv preprint arXiv:2107.02314},
  year={2021}
}
```

---

## 12. Contact

**Author**: Surya Hariharan  
**Email**: [your-email@domain.com]  
**GitHub**: [github.com/Surya-Hariharan](https://github.com/Surya-Hariharan)  
**LinkedIn**: [linkedin.com/in/your-profile](https://linkedin.com/in/your-profile)

---

## License

MIT License - see [LICENSE](LICENSE) file for details.

---

**Last Updated**: February 22, 2026  
**Status**: Active Development - Baseline Model Complete  
**Next Milestone**: Bayesian Uncertainty Quantification (Q2 2026)
