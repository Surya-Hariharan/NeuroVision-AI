# Dataset Regeneration Guide

## Overview
This guide provides step-by-step instructions for regenerating the BraTS 2021 dataset with corrected per-volume z-score normalization.

## Changes from Previous Version

### Before (INCORRECT)
```python
# Min-max normalization [0, 1]
flair_data = (flair_data - flair_data.min()) / (flair_data.max() - flair_data.min() + 1e-8)
```
**Problem**: This approach doesn't standardize variance and creates inconsistent intensity distributions across volumes.

### After (CORRECT)
```python
# Z-score normalization (foreground voxels only)
mask = flair_data > 0
volume_mean = flair_data[mask].mean()
volume_std = flair_data[mask].std()
flair_data[mask] = (flair_data[mask] - volume_mean) / (volume_std + 1e-8)
```
**Benefits**:
- Standardized distribution: mean ≈ 0, std ≈ 1
- Preserves relative intensity relationships
- Background voxels remain 0 (not normalized)
- Consistent with medical imaging best practices

## Expected Data Properties

### After Regeneration

| Property | Expected Value | Verification |
|----------|---------------|--------------|
| **dtype** | `float32` | `slice.dtype` |
| **shape** | `(3, 224, 224)` | `slice.shape` |
| **mean** | ≈ 0 (±0.5) | `slice.mean()` |
| **std** | ≈ 1 (0.5-2.0) | `slice.std()` |
| **range** | ≈ [-5, +5] | `(slice.min(), slice.max())` |

### Current Data Issues
Based on `verify_normalization.py` results:
- ❌ std = 0.3-0.5 (should be ≈ 1)
- ❌ range has outliers up to 14.96
- ✅ mean ≈ 0 (correct)

## Prerequisites

1. **Raw Data**: Ensure BraTS 2021 raw data exists:
   ```
   data/raw/brats2021/
   ├── BraTS2021_00002/
   │   ├── BraTS2021_00002_flair.nii.gz
   │   └── BraTS2021_00002_seg.nii.gz
   └── ...
   ```

2. **Split Assignments**: Verify `data/splits.json` is present

3. **Dependencies**:
   ```bash
   pip install numpy pandas nibabel tqdm
   ```

## Regeneration Steps

### Step 1: Backup Current Data (Optional)
```bash
# Create backup
Move-Item data/processed data/processed_backup_$(Get-Date -Format 'yyyyMMdd_HHmmss')
```

### Step 2: Clean Output Directory
```bash
# Remove old processed data
Remove-Item -Recurse -Force data/processed/train/*
Remove-Item -Recurse -Force data/processed/val/*
Remove-Item -Recurse -Force data/processed/test/*
Remove-Item -Force data/processed/metadata.csv
```

### Step 3: Run Extraction Pipeline
```bash
python -m src.data.extract_slices
```

**Expected Output**:
```
Dataset version written to: data/processed/DATA_VERSION.txt

Processing train split: 150 patients
Volume normalization statistics (first 5 patients):
  BraTS2021_00002: mean=486.234, std=612.345, range=[-4.823, 4.156]
  BraTS2021_00005: mean=512.678, std=598.123, range=[-5.012, 4.987]
  ...

Processing val split: 50 patients
...

Processing test split: 50 patients
...

======================================================================
OVERALL DATASET STATISTICS (per-volume normalization)
======================================================================
Total volumes processed: 250

Original intensity statistics (before normalization):
  Mean across volumes: 495.234 ± 102.456
  Std across volumes:  605.789 ± 134.567

Normalized intensity range (after z-score):
  Min: -6.234
  Max: 6.987
  Expected range: approximately [-5, +5]

Preprocessing complete!
Total slices: 15380
Metadata saved to: data/processed/metadata.csv

Class distribution:
split  label
train  0        4532
       1        3218
val    0        1823
       1        1045
test   0        2987
       1        1775
======================================================================
```

### Step 4: Verify Normalization
```bash
python verify_normalization.py
```

**Expected Output**:
```
Checking 5 random samples from train split...
✓ Sample 1: mean=-0.023, std=0.987, range=[-4.23, 4.56] - PASS
✓ Sample 2: mean=0.045, std=1.123, range=[-5.12, 4.98] - PASS
...

Checking 5 random samples from val split...
...

Summary Statistics:
Train - mean: 0.012±0.156, std: 1.023±0.234, range: [-5.234, 5.456]
Val   - mean: -0.008±0.178, std: 0.987±0.198, range: [-4.987, 5.123]
Test  - mean: 0.034±0.145, std: 1.056±0.267, range: [-5.456, 5.789]

✅ All samples pass normalization checks!
```

### Step 5: Verify Dataset Version
```bash
Get-Content data/processed/DATA_VERSION.txt
```

**Expected Output**:
```
zscore_v1
Normalization: Per-volume z-score (mean=0, std=1)
No ImageNet normalization applied
```

## Validation Checklist

After regeneration, verify:

- [ ] `DATA_VERSION.txt` shows `zscore_v1`
- [ ] All splits (train/val/test) contain .npy files
- [ ] `metadata.csv` has correct number of rows
- [ ] `verify_normalization.py` passes all checks
- [ ] Mean ≈ 0 across all samples
- [ ] Std ≈ 1 across all samples
- [ ] Range approximately [-5, +5] with few outliers
- [ ] No NaN or Inf values in data

## Troubleshooting

### Issue: Memory Error During Processing
**Solution**: Process in batches by modifying `preprocess_dataset()`:
```python
# Process only specific patients
patient_ids_subset = patient_ids[:50]  # First 50 patients
```

### Issue: NIfTI Loading Fails
**Error**: `FileNotFoundError` or `nibabel.filebasedimages.ImageFileError`

**Solution**:
1. Verify raw data paths in `splits.json`
2. Check file permissions
3. Ensure nibabel version compatibility

### Issue: Normalization Statistics Look Wrong
**Symptoms**: std >> 1 or mean >> 0 after normalization

**Diagnosis**:
```python
# Add debugging in preprocess_patient()
print(f"Before norm: mean={flair_data[mask].mean():.2f}, std={flair_data[mask].std():.2f}")
print(f"After norm: mean={flair_data[mask].mean():.6f}, std={flair_data[mask].std():.6f}")
```

### Issue: Background Values Not Zero
**Symptoms**: Background pixels have non-zero values

**Check**:
```python
# Verify mask is correctly applied
assert (flair_data[~mask] == 0).all(), "Background should remain zero"
```

## Post-Regeneration Training

Once data passes verification, retrain models:

```bash
# Baseline validation (5 epochs)
python -m src.training.train --config configs/baseline_validation.yaml

# Full training
python -m src.training.train --config configs/baseline.yaml
```

Monitor for:
- Stable gradient norms (< 100)
- Smooth loss convergence
- Input distributions centered at 0
- No NaN/Inf during training

## Dataset Version History

| Version | Date | Normalization | Notes |
|---------|------|---------------|-------|
| `zscore_v1` | 2026-02-23 | Per-volume z-score (foreground only) | Current version |
| Previous | Unknown | Min-max + ImageNet | Deprecated |

## References

- BraTS normalization documentation: [src/data/extract_slices.py](src/data/extract_slices.py)
- Verification script: [verify_normalization.py](verify_normalization.py)
- Training pipeline: [src/training/trainer.py](src/training/trainer.py)
