"""Temporary script to verify data normalization ranges"""

import numpy as np
import os
from pathlib import Path

def check_data_range(data_dir, num_samples=10):
    """Check min/max/mean/std of saved .npy files"""
    data_path = Path(data_dir)
    files = sorted([f for f in data_path.glob("*.npy")])[:num_samples]
    
    print(f"\nChecking {len(files)} files from {data_dir}:")
    print(f"{'Filename':<50} {'Min':>8} {'Max':>8} {'Mean':>8} {'Std':>8}")
    print("=" * 90)
    
    all_mins, all_maxs, all_means, all_stds = [], [], [], []
    
    for f in files:
        data = np.load(f)
        
        # Skip if all zeros (empty slice)
        if data.max() == 0:
            continue
            
        dmin, dmax, dmean, dstd = data.min(), data.max(), data.mean(), data.std()
        all_mins.append(dmin)
        all_maxs.append(dmax)
        all_means.append(dmean)
        all_stds.append(dstd)
        
        print(f"{f.name:<50} {dmin:8.3f} {dmax:8.3f} {dmean:8.3f} {dstd:8.3f}")
    
    if all_mins:
        print("=" * 90)
        print(f"{'OVERALL':<50} {min(all_mins):8.3f} {max(all_maxs):8.3f} {np.mean(all_means):8.3f} {np.mean(all_stds):8.3f}")
        print()

if __name__ == "__main__":
    # Check test data
    check_data_range("data/processed/test", num_samples=20)
    
    # Check train data (if exists)
    if Path("data/processed/train").exists():
        check_data_range("data/processed/train", num_samples=20)
