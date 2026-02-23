"""
Slice Extraction Pipeline for BraTS 2021 Dataset

This module documents the preprocessing pipeline for extracting 2D slices
from 3D brain MRI volumes with patient-level train/val/test splits.

===============================================================================
MRI NORMALIZATION STRATEGY (CRITICAL)
===============================================================================

MRI slices are z-score normalized per volume. No ImageNet normalization applied.

Rationale:
- MRI intensity distributions differ fundamentally from natural RGB images
- ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
  are designed for RGB natural images, NOT medical imaging
- Z-score normalization provides consistent intensity scaling across volumes
- ResNet can fine-tune naturally on domain-specific normalized data

Step-by-step normalization process:

1. Load raw FLAIR volume from NIfTI file (values vary by scanner/sequence)

2. Per-volume z-score normalization (ONLY on foreground voxels):
   mask = volume > 0
   mean = volume[mask].mean()
   std = volume[mask].std()
   volume[mask] = (volume[mask] - mean) / (std + 1e-8)
   
   Result: values centered at 0, std=1, typically in range [-5, +5]
   Background voxels remain 0 (no normalization applied)

3. Extract 2D slice and create 3-channel pseudo-3D input via slice stacking

4. Duplicate grayscale slice across 3 channels for ResNet compatibility:
   slice_3ch = np.stack([slice, slice, slice], axis=0)  # (3, H, W)

5. Save as float32 .npy file

IMPORTANT: Saved .npy files are ALREADY Z-SCORE NORMALIZED. Do NOT apply any
additional normalization during training or inference. The transforms.py and 
inference.py modules should only resize and convert to tensors.

Expected tensor properties:
- dtype: float32
- shape: (3, H, W) - grayscale slice duplicated to 3 channels (channels-first)
- value range: approximately [-5, +5] (typical for z-score normalized MRI)
- mean: approximately 0
- std: approximately 1

===============================================================================

Pipeline:
1. Load patient-level split assignments from splits.json
2. For each patient, load 3D FLAIR volume (240×240×155)
3. Extract 2D slices along axial axis
4. Compute Tumor Area Ratio (TAR) for each slice
5. Apply TAR labeling: label = 1 if TAR ≥ 1%, else 0
6. Stack 3 consecutive slices as channels (pseudo-3D input)
7. Apply z-score normalization per volume
8. Save as .npy files with metadata

TAR Labeling Strategy:
- Tumor Area Ratio = (tumor pixels) / (total pixels) × 100%
- Binary threshold: TAR ≥ 1% → positive class
- Ensures both spatial context and tissue-level detection
- Patient-level splits prevent data leakage

3-Slice Stacking:
- For slice i, create input: [slice_{i-1}, slice_i, slice_{i+1}]
- Provides limited 3D context while keeping 2D architecture
- Boundary slices: pad with zeros or duplicate edge slices

File Structure:
data/
├── raw/
│   └── brats2021/
│       ├── BraTS2021_00002/
│       │   └── BraTS2021_00002_flair.nii.gz
│       └── ...
├── processed/
│   ├── train/
│   │   ├── BraTS2021_01417_slice_001.npy  # (3, 224, 224) float32, normalized
│   │   └── ...
│   ├── val/
│   └── test/
│   └── metadata.csv
└── splits.json

Metadata Format (CSV):
patient_id,slice_index,split,filename,label,tar
BraTS2021_01417,1,train,BraTS2021_01417_slice_001.npy,0,0.0
BraTS2021_01417,45,train,BraTS2021_01417_slice_045.npy,1,2.3
...

Usage:
    This file serves as documentation. The actual preprocessing has been
    completed and data exists in data/processed/. To reprocess:
    
    1. Load splits.json to get patient IDs per split
    2. For each patient:
        - Load FLAIR volume from raw/brats2021/
        - Extract slices and compute TAR
        - Apply 3-slice stacking
        - Resize to 224×224
        - Normalize intensity using per-volume z-score (foreground voxels only)
        - Save to processed/{split}/ as float32 .npy
    3. Generate metadata.csv with all slice information
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import nibabel as nib
from tqdm import tqdm
from datetime import datetime


def load_patient_splits(splits_path: str) -> Dict[str, List[str]]:
    """
    Load patient-level split assignments
    
    Args:
        splits_path: Path to splits.json
        
    Returns:
        Dictionary with 'train', 'val', 'test' keys mapping to patient ID lists
    """
    with open(splits_path, 'r') as f:
        splits = json.load(f)
    
    return splits


def compute_tar(segmentation_slice: np.ndarray) -> float:
    """
    Compute Tumor Area Ratio for a single slice
    
    TAR = (number of tumor pixels) / (total pixels) × 100%
    
    Args:
        segmentation_slice: 2D segmentation mask (H, W)
                           0 = background, >0 = tumor regions
        
    Returns:
        TAR percentage [0, 100]
    """
    total_pixels = segmentation_slice.size
    tumor_pixels = np.count_nonzero(segmentation_slice)
    tar = (tumor_pixels / total_pixels) * 100.0
    
    return tar


def label_from_tar(tar: float, threshold: float = 1.0) -> int:
    """
    Convert TAR to binary label
    
    Args:
        tar: Tumor Area Ratio percentage
        threshold: TAR threshold for positive class (default: 1%)
        
    Returns:
        Binary label: 1 if TAR >= threshold, else 0
    """
    return 1 if tar >= threshold else 0


def stack_slices(
    volume: np.ndarray,
    slice_idx: int,
    num_slices: int = 3
) -> np.ndarray:
    """
    Create multi-slice input by stacking consecutive slices
    
    Args:
        volume: 3D volume (H, W, D)
        slice_idx: Index of center slice
        num_slices: Number of slices to stack (default: 3)
        
    Returns:
        Stacked slices (H, W, num_slices)
    """
    D = volume.shape[2]
    half = num_slices // 2
    
    slices = []
    for offset in range(-half, half + 1):
        idx = slice_idx + offset
        
        # Handle boundaries
        if idx < 0:
            idx = 0  # Use first slice
        elif idx >= D:
            idx = D - 1  # Use last slice
        
        slices.append(volume[:, :, idx])
    
    # Stack along channel dimension
    stacked = np.stack(slices, axis=-1)  # (H, W, 3)
    
    return stacked


def preprocess_patient(
    patient_id: str,
    raw_dir: Path,
    output_dir: Path,
    split: str,
    img_size: int = 224,
    tar_threshold: float = 1.0,
    log_stats: bool = False
) -> Tuple[List[Dict], Dict]:
    """
    Process all slices for a single patient
    
    Args:
        patient_id: Patient identifier (e.g., 'BraTS2021_00002')
        raw_dir: Directory containing raw NIfTI files
        output_dir: Directory to save processed slices
        split: Data split ('train', 'val', or 'test')
        img_size: Target image size for resizing
        tar_threshold: TAR threshold for labeling
        log_stats: Whether to log normalization statistics
        
    Returns:
        Tuple of (metadata list, volume stats dict)
    """
    # Load FLAIR volume and segmentation
    patient_dir = raw_dir / patient_id
    flair_path = patient_dir / f"{patient_id}_flair.nii.gz"
    seg_path = patient_dir / f"{patient_id}_seg.nii.gz"
    
    flair_img = nib.load(str(flair_path))
    flair_data = flair_img.get_fdata()  # (H, W, D)
    
    seg_img = nib.load(str(seg_path))
    seg_data = seg_img.get_fdata()  # (H, W, D)
    
    # Z-score normalization per volume (only on foreground voxels)
    mask = flair_data > 0
    volume_mean = flair_data[mask].mean()
    volume_std = flair_data[mask].std()
    flair_data[mask] = (flair_data[mask] - volume_mean) / (volume_std + 1e-8)
    
    # Store volume statistics
    volume_stats = {
        'patient_id': patient_id,
        'mean': volume_mean,
        'std': volume_std,
        'min': flair_data[mask].min(),
        'max': flair_data[mask].max()
    }
    
    if log_stats:
        print(f"  {patient_id}: mean={volume_mean:.3f}, std={volume_std:.3f}, "
              f"range=[{volume_stats['min']:.3f}, {volume_stats['max']:.3f}]")
    
    D = flair_data.shape[2]
    metadata = []
    
    # Process each slice
    for slice_idx in range(D):
        # Compute TAR
        seg_slice = seg_data[:, :, slice_idx]
        tar = compute_tar(seg_slice)
        label = label_from_tar(tar, tar_threshold)
        
        # Stack 3 slices (pseudo-3D)
        stacked = stack_slices(flair_data, slice_idx, num_slices=3)
        
        # Resize to target size
        # Use interpolation library (cv2, skimage, etc.)
        # stacked_resized = resize(stacked, (img_size, img_size))
        
        # Save slice
        filename = f"{patient_id}_slice_{slice_idx+1:03d}.npy"
        filepath = output_dir / split / filename
        # np.save(filepath, stacked_resized)
        
        # Record metadata
        metadata.append({
            'patient_id': patient_id,
            'slice_index': slice_idx + 1,
            'split': split,
            'filename': filename,
            'label': label,
            'tar': round(tar, 4)
        })
    
    return metadata, volume_stats


def preprocess_dataset(
    raw_dir: str,
    processed_dir: str,
    splits_path: str,
    img_size: int = 224,
    tar_threshold: float = 1.0
):
    """
    Preprocess entire BraTS dataset with patient-level splits
    
    Args:
        raw_dir: Directory containing raw BraTS data
        processed_dir: Directory to save processed slices
        splits_path: Path to splits.json
        img_size: Target image size
        tar_threshold: TAR threshold for labeling
    """
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    
    # Load splits
    splits = load_patient_splits(splits_path)
    
    # Create output directories
    for split in ['train', 'val', 'test']:
        (processed_dir / split).mkdir(parents=True, exist_ok=True)
    
    # Dataset versioning with timestamp
    version_file = processed_dir / 'DATA_VERSION.txt'
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(version_file, 'w') as f:
        f.write('version: zscore_v1\n')
        f.write('normalization: per-volume z-score\n')
        f.write('expected_mean: ~0\n')
        f.write('expected_std: ~1\n')
        f.write(f'date_generated: {timestamp}\n')
    print(f"\nDataset version written to: {version_file}\n")
    
    # Process all patients
    all_metadata = []
    all_volume_stats = []
    global_slice_values = []  # Track all normalized slice values for global stats
    
    for split in ['train', 'val', 'test']:
        patient_ids = splits.get(split, [])
        
        print(f"\nProcessing {split} split: {len(patient_ids)} patients")
        print("Volume normalization statistics (first 5 patients):")
        
        for idx, patient_id in enumerate(tqdm(patient_ids)):
            try:
                # Log stats for first 5 patients per split
                log_stats = (idx < 5)
                
                metadata, volume_stats = preprocess_patient(
                    patient_id=patient_id,
                    raw_dir=raw_dir,
                    output_dir=processed_dir,
                    split=split,
                    img_size=img_size,
                    tar_threshold=tar_threshold,
                    log_stats=log_stats
                )
                all_metadata.extend(metadata)
                all_volume_stats.append(volume_stats)
                
                # Collect normalized values for global statistics
                # (Sample 10 slices per volume to avoid memory issues)
                for meta in metadata[:10]:
                    slice_path = processed_dir / split / meta['filename']
                    if slice_path.exists():
                        slice_data = np.load(slice_path)
                        global_slice_values.append(slice_data.flatten()[:1000])  # Sample 1000 pixels
                        
            except Exception as e:
                print(f"Error processing {patient_id}: {e}")
    
    # Save metadata
    df = pd.DataFrame(all_metadata)
    metadata_path = processed_dir / 'metadata.csv'
    df.to_csv(metadata_path, index=False)
    
    # Compute overall dataset statistics
    stats_df = pd.DataFrame(all_volume_stats)
    
    # Compute global statistics from sampled slices
    if global_slice_values:
        global_values = np.concatenate(global_slice_values)
        global_mean = global_values.mean()
        global_std = global_values.std()
        global_min = global_values.min()
        global_max = global_values.max()
    else:
        global_mean = global_std = global_min = global_max = 0.0
    
    print(f"\n{'='*70}")
    print("OVERALL DATASET STATISTICS (per-volume normalization)")
    print(f"{'='*70}")
    print(f"Total volumes processed: {len(stats_df)}")
    print(f"\nOriginal intensity statistics (before normalization):")
    print(f"  Mean across volumes: {stats_df['mean'].mean():.3f} ± {stats_df['mean'].std():.3f}")
    print(f"  Std across volumes:  {stats_df['std'].mean():.3f} ± {stats_df['std'].std():.3f}")
    print(f"\nNormalized intensity range (after z-score):")
    print(f"  Per-volume min: {stats_df['min'].min():.3f}")
    print(f"  Per-volume max: {stats_df['max'].max():.3f}")
    print(f"  Expected range: approximately [-5, +5]")
    print(f"\nGLOBAL DATASET STATISTICS (sampled):")
    print(f"  Dataset global mean: {global_mean:.6f}")
    print(f"  Dataset global std:  {global_std:.6f}")
    print(f"  Dataset min:         {global_min:.3f}")
    print(f"  Dataset max:         {global_max:.3f}")
    print(f"\nPreprocessing complete!")
    print(f"Total slices: {len(df)}")
    print(f"Metadata saved to: {metadata_path}")
    print(f"\nClass distribution:")
    print(df.groupby(['split', 'label']).size())
    print(f"\n{'='*70}")


if __name__ == '__main__':
    """
    Example usage:
    
    python -m src.data.extract_slices
    """
    
    # Configuration - ISOLATED REGENERATION
    RAW_DIR = "data/raw/brats2021"
    PROCESSED_DIR = "data/processed_zscore_v1"  # NEW ISOLATED DIRECTORY
    SPLITS_PATH = "data/splits.json"
    IMG_SIZE = 224
    TAR_THRESHOLD = 1.0
    
    print("="*70)
    print("DATASET REGENERATION WITH Z-SCORE NORMALIZATION")
    print("="*70)
    print(f"Output directory: {PROCESSED_DIR}")
    print("Normalization: Per-volume z-score (foreground voxels only)")
    print("Old data preserved in: data/processed/")
    print("="*70)
    print("\nTo run regeneration, uncomment the function call below:")
    
    # Uncomment to run preprocessing:
    # preprocess_dataset(
    #     raw_dir=RAW_DIR,
    #     processed_dir=PROCESSED_DIR,
    #     splits_path=SPLITS_PATH,
    #     img_size=IMG_SIZE,
    #     tar_threshold=TAR_THRESHOLD
    # )
