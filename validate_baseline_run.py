"""
Pre-run Validation Script for Baseline Experiment

Validates data normalization and first batch statistics before training.
"""

import sys
import torch
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import load_config
from src.data import create_dataloaders, get_train_transforms, get_val_transforms
from src.utils.seed import set_seed


def validate_first_batch(config):
    """
    Validates first batch statistics
    
    Checks:
    - Data loads correctly
    - Mean ≈ 0 (|mean| < 0.5)
    - Std ≈ 1 (0.5 < std < 2.0)
    """
    
    print("\n" + "="*70)
    print("STEP 1 — PRE-RUN VALIDATION")
    print("="*70)
    
    # Set seed for reproducibility
    set_seed(config.seed)
    
    # 1. Confirm config points to correct data
    print(f"\n✓ Config dataset path: {config.data_root}")
    data_version_file = Path(config.data_root) / "DATA_VERSION.txt"
    
    if data_version_file.exists():
        with open(data_version_file, 'r') as f:
            version = f.read().strip()
        print(f"✓ Dataset version: {version}")
    else:
        print(f"⚠ No DATA_VERSION.txt found")
    
    # Check data files exist
    print(f"\n✓ Checking data files...")
    train_data = Path(config.data_root) / config.get('data.train_data')
    train_labels = Path(config.data_root) / config.get('data.train_labels')
    val_data = Path(config.data_root) / config.get('data.val_data')
    val_labels = Path(config.data_root) / config.get('data.val_labels')
    
    for path, name in [
        (train_data, "Train data"),
        (train_labels, "Train labels"),
        (val_data, "Val data"),
        (val_labels, "Val labels")
    ]:
        assert path.exists(), f"{name} not found: {path}"
        print(f"  ✓ {name}: {path.name}")
    
    # 2. Create dataloaders
    print(f"\n✓ Creating dataloaders...")
    img_size = config.get('data.img_size', 224)
    
    # Build file paths
    data_root = Path(config.data_root)
    train_data_path = data_root / config['data']['train_data']
    train_labels_path = data_root / config['data']['train_labels']
    val_data_path = data_root / config['data']['val_data']
    val_labels_path = data_root / config['data']['val_labels']
    
    train_loader, val_loader = create_dataloaders(
        train_data_path=str(train_data_path),
        train_labels_path=str(train_labels_path),
        val_data_path=str(val_data_path),
        val_labels_path=str(val_labels_path),
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        train_transform=get_train_transforms(img_size=img_size),
        val_transform=get_val_transforms(img_size=img_size)
    )
    
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    # 3. Get first batch and compute statistics
    print(f"\n✓ Loading first batch...")
    first_batch = next(iter(train_loader))
    images, labels = first_batch
    
    print(f"  Batch shape: {images.shape}")
    print(f"  Labels shape: {labels.shape}")
    
    # Compute statistics
    batch_min = images.min().item()
    batch_max = images.max().item()
    batch_mean = images.mean().item()
    batch_std = images.std().item()
    
    print(f"\n" + "="*70)
    print("FIRST BATCH STATISTICS")
    print("="*70)
    print(f"  Min:  {batch_min:>8.4f}")
    print(f"  Max:  {batch_max:>8.4f}")
    print(f"  Mean: {batch_mean:>8.4f}")
    print(f"  Std:  {batch_std:>8.4f}")
    
    # 4. Validate assertions
    print(f"\n" + "="*70)
    print("VALIDATION CHECKS")
    print("="*70)
    
    mean_valid = abs(batch_mean) < 0.5
    std_valid = 0.5 < batch_std < 2.0
    
    print(f"  abs(mean) < 0.5:     {mean_valid} ({'PASS' if mean_valid else 'FAIL'})")
    print(f"  0.5 < std < 2.0:     {std_valid} ({'PASS' if std_valid else 'FAIL'})")
    
    if not mean_valid:
        print(f"\n  ⚠ WARNING: Mean is outside expected range!")
        print(f"     Expected: |mean| < 0.5")
        print(f"     Got: {batch_mean:.4f}")
    
    if not std_valid:
        print(f"\n  ⚠ WARNING: Std is outside expected range!")
        print(f"     Expected: 0.5 < std < 2.0")
        print(f"     Got: {batch_std:.4f}")
    
    all_valid = mean_valid and std_valid
    
    print(f"\n" + "="*70)
    if all_valid:
        print("✓ VALIDATION PASSED - Data is properly normalized")
    else:
        print("✗ VALIDATION FAILED - Check normalization")
    print("="*70 + "\n")
    
    return all_valid


def main():
    """Run pre-run validation"""
    
    # Load config
    config_path = "configs/baseline.yaml"
    config = load_config(config_path)
    
    # Run validation
    success = validate_first_batch(config)
    
    if success:
        print("✓ Ready to proceed with training")
        sys.exit(0)
    else:
        print("✗ Fix validation issues before training")
        sys.exit(1)


if __name__ == "__main__":
    main()
