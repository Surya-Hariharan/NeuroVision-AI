"""NeuroVision AI - Brain Tumor Classification

A research-grade deep learning framework for 2D brain tumor tissue detection
using BraTS 2021 dataset with patient-level splits and TAR-based labeling.

Key Features:
    - Patient-level train/val/test splits
    - TAR-based labeling (Tumor Area Ratio ≥ 1%)
    - 3-slice stacking (pseudo-3D input)
    - Deterministic baseline ResNet34
    - Optional Bayesian ResNet34 with uncertainty quantification
    - Modular architecture for extensions
"""

__version__ = '2.0.0'
__author__ = 'NeuroVision AI Team'

from .config import load_config, Config

__all__ = ['load_config', 'Config']
