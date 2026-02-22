"""
Reproducibility utilities for setting random seeds
"""

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = False):
    """
    Set random seeds for reproducibility
    
    Args:
        seed: Random seed value
        deterministic: If True, use deterministic algorithms (slower but reproducible)
    """
    # Python random
    random.seed(seed)
    
    # Numpy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Environment variable for Python hash seed
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    if deterministic:
        # Make CuDNN deterministic
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # Use deterministic algorithms
        torch.use_deterministic_algorithms(True, warn_only=True)
        
        print(f"✓ Seed set to {seed} (deterministic mode)")
    else:
        # Allow non-deterministic for speed
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        
        print(f"✓ Seed set to {seed} (fast mode)")


def seed_worker(worker_id):
    """
    Seed function for DataLoader workers
    
    Use with DataLoader:
        g = torch.Generator()
        g.manual_seed(seed)
        DataLoader(..., worker_init_fn=seed_worker, generator=g)
    
    Args:
        worker_id: Worker process ID
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
