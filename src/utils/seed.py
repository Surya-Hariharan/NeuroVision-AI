"""
Reproducibility utilities for setting random seeds

Ensures deterministic behavior across Python, NumPy, and PyTorch for
reproducible experiments. Essential for research-grade ML projects.
"""

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = False):
    """
    Set random seeds for full reproducibility
    
    Sets seeds for:
        - Python's random module
        - NumPy
        - PyTorch (CPU and CUDA)
        - CuDNN backend
        - Python hash seed
    
    Args:
        seed: Random seed value (default: 42)
        deterministic: If True, use deterministic algorithms (slower but reproducible)
                      If False, allow non-deterministic for speed
    
    Note:
        Deterministic mode may reduce performance but ensures exact reproducibility.
        Fast mode (deterministic=False) still sets seeds but allows CuDNN optimizations.
    """
    # Python random
    random.seed(seed)
    
    # Numpy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU
    
    # Environment variable for Python hash seed
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    if deterministic:
        # Make CuDNN deterministic (slower but reproducible)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # Use deterministic algorithms where available
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except:
            # Older PyTorch versions
            pass
        
        print(f"[OK] Random seed set to {seed} (deterministic mode - reproducible)")
    else:
        # Allow CuDNN optimizations (faster but not fully reproducible)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        
        print(f"[OK] Random seed set to {seed} (fast mode - seeds set, CuDNN optimized)")


def seed_worker(worker_id):
    """
    Seed function for DataLoader worker processes
    
    Ensures each DataLoader worker has a different but deterministic seed.
    Use with DataLoader for reproducible data loading with multiple workers.
    
    Example:
        ```python
        from torch.utils.data import DataLoader
        
        g = torch.Generator()
        g.manual_seed(42)
        
        loader = DataLoader(
            dataset,
            batch_size=32,
            num_workers=4,
            worker_init_fn=seed_worker,
            generator=g
        )
        ```
    
    Args:
        worker_id: Worker process ID (assigned by DataLoader)
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
