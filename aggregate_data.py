"""
Aggregate individual .npy slices into train/val arrays for training

This script reads metadata.csv and aggregates individual slice files
into the format expected by the training pipeline:
- X_train.npy: (N, C, H, W) array
- y_train.npy: (N,) array
- X_val.npy: (N, C, H, W) array  
- y_val.npy: (N,) array
"""

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

def aggregate_data(metadata_csv: str, data_dir: str, max_samples: int = None):
    """
    Aggregate individual slices into train/val arrays
    
    Args:
        metadata_csv: Path to metadata.csv
        data_dir: Directory containing processed slices
        max_samples: Maximum samples per split (None = all)
    """
    print("Loading metadata...")
    df = pd.read_csv(metadata_csv)
    
    data_path = Path(data_dir)
    
    for split in ['train', 'val']:
        print(f"\nProcessing {split} split...")
        split_df = df[df['split'] == split]
        
        # Limit samples if specified
        if max_samples:
            split_df = split_df.head(max_samples)
            print(f"  Limited to {len(split_df)} samples for validation")
        
        X_list = []
        y_list = []
        
        print(f"  Loading {len(split_df)} slices...")
        for idx, row in tqdm(split_df.iterrows(), total=len(split_df)):
            filepath = data_path / split / row['filename']
            
            if not filepath.exists():
                print(f"  Warning: {filepath} not found, skipping")
                continue
            
            # Load slice
            slice_data = np.load(filepath)  # Expected shape: (C, H, W)
            
            # Skip empty slices
            if slice_data.max() == 0:
                continue
            
            X_list.append(slice_data)
            y_list.append(row['label'])
        
        # Stack into arrays
        if X_list:
            X = np.stack(X_list, axis=0)  # (N, C, H, W)
            y = np.array(y_list, dtype=np.float32)  # (N,)
            
            # Save
            X_path = data_path / f"X_{split}.npy"
            y_path = data_path / f"y_{split}.npy"
            
            np.save(X_path, X)
            np.save(y_path, y)
            
            print(f"  Saved {split} data:")
            print(f"    X: {X.shape}, dtype: {X.dtype} -> {X_path}")
            print(f"    y: {y.shape}, dtype: {y.dtype} -> {y_path}")
            print(f"    Value range: [{X.min():.3f}, {X.max():.3f}]")
            print(f"    Class distribution: {np.bincount(y.astype(int))}")
        else:
            print(f"  No valid samples found for {split}")


if __name__ == "__main__":
    # For validation training, use subset of data
    aggregate_data(
        metadata_csv="data/processed/metadata.csv",
        data_dir="data/processed",
        max_samples=500  # Use 500 samples per split for quick validation
    )
    
    print("\n✓ Data aggregation complete!")
    print("Ready for validation training.")
