"""
Verify MRI data normalization properties

This script checks that saved .npy slices have the expected z-score normalization
properties: mean≈0, std≈1, range≈[-5, +5].

Expected for z-score normalized MRI data:
- Mean: approximately 0 (within ±0.5)
- Std: approximately 1 (within 0.5-2.0)
- Min: > -6 (typically -5 to -3)
- Max: < 6 (typically +3 to +5)
"""

import numpy as np
from pathlib import Path
import random

def verify_normalization(data_dir: str = "data/processed", n_samples: int = 5):
    """
    Verify normalization properties of random .npy slices
    
    Args:
        data_dir: Directory containing processed data splits
        n_samples: Number of random samples to check per split
    """
    data_path = Path(data_dir)
    
    print("="*80)
    print("MRI DATA NORMALIZATION VERIFICATION")
    print("="*80)
    print("\nExpected properties for z-score normalized MRI data:")
    print("  Mean: ≈0 (within ±0.5)")
    print("  Std:  ≈1 (within 0.5-2.0)")
    print("  Min:  > -6 (typically -5 to -3)")
    print("  Max:  < 6 (typically +3 to +5)")
    print("="*80)
    
    for split in ['train', 'val', 'test']:
        split_path = data_path / split
        
        if not split_path.exists():
            print(f"\n⚠️  {split.upper()} split not found at {split_path}")
            continue
        
        # Get all .npy files
        npy_files = list(split_path.glob("*.npy"))
        
        if not npy_files:
            print(f"\n⚠️  No .npy files found in {split} split")
            continue
        
        # Sample random files
        sample_files = random.sample(npy_files, min(n_samples, len(npy_files)))
        
        print(f"\n{'='*80}")
        print(f"{split.upper()} SPLIT - Checking {len(sample_files)} random samples")
        print(f"{'='*80}")
        print(f"{'Filename':<50} {'Min':>8} {'Max':>8} {'Mean':>8} {'Std':>8}")
        print("-"*80)
        
        stats = {'min': [], 'max': [], 'mean': [], 'std': []}
        issues = []
        
        for f in sample_files:
            try:
                data = np.load(f)
                
                # Skip all-zero slices
                if data.max() == 0:
                    continue
                
                dmin = data.min()
                dmax = data.max()
                dmean = data.mean()
                dstd = data.std()
                
                stats['min'].append(dmin)
                stats['max'].append(dmax)
                stats['mean'].append(dmean)
                stats['std'].append(dstd)
                
                # Check for issues
                status = "✓"
                if abs(dmean) > 0.5:
                    status = "⚠"
                    issues.append(f"{f.name}: mean={dmean:.3f} (expected ≈0)")
                if dstd < 0.5 or dstd > 2.0:
                    status = "⚠"
                    issues.append(f"{f.name}: std={dstd:.3f} (expected ≈1)")
                if dmin < -6 or dmax > 6:
                    status = "⚠"
                    issues.append(f"{f.name}: range=[{dmin:.3f}, {dmax:.3f}] (expected ≈[-5, +5])")
                
                print(f"{f.name:<50} {dmin:8.3f} {dmax:8.3f} {dmean:8.3f} {dstd:8.3f} {status}")
                
            except Exception as e:
                print(f"{f.name:<50} ERROR: {e}")
        
        # Summary statistics
        if stats['mean']:
            print("-"*80)
            print(f"{'OVERALL STATISTICS':<50}", end="")
            print(f" {min(stats['min']):8.3f} {max(stats['max']):8.3f}", end="")
            print(f" {np.mean(stats['mean']):8.3f} {np.mean(stats['std']):8.3f}")
            
            # Assessment
            print("\nAssessment:")
            if not issues:
                print("  ✅ All samples are correctly z-score normalized")
            else:
                print("  ⚠️  Some normalization issues detected:")
                for issue in issues[:3]:  # Show first 3 issues
                    print(f"     - {issue}")
                if len(issues) > 3:
                    print(f"     - ... and {len(issues)-3} more issues")
    
    print("\n" + "="*80)
    print("VERIFICATION COMPLETE")
    print("="*80)


if __name__ == "__main__":
    # Check 5 random samples per split
    verify_normalization(n_samples=5)
