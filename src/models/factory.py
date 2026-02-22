"""
Model factory for creating and loading models

Centralizes model instantiation logic to avoid duplication across training and evaluation scripts.
"""

import torch
import torch.nn as nn
from typing import Optional
from pathlib import Path

from .resnet_baseline import BaselineResNet34
from .bayesian_resnet import TumorNet34Bayes


def create_model(
    model_name: str,
    num_classes: int = 1,
    dropout_p: float = 0.5,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    in_channels: int = 3
) -> nn.Module:
    """
    Create a model instance based on model configuration
    
    Args:
        model_name: Name of the model ('BaselineResNet34' or 'TumorNet34Bayes')
        num_classes: Number of output classes
        dropout_p: Dropout probability
        pretrained: Whether to use pretrained weights (ImageNet for baseline)
        freeze_backbone: Whether to freeze backbone weights
        in_channels: Number of input channels (default: 3)
        
    Returns:
        Model instance
        
    Raises:
        ValueError: If model_name is not recognized
    """
    if model_name == 'BaselineResNet34':
        model = BaselineResNet34(
            in_channels=in_channels,
            num_classes=num_classes,
            dropout_p=dropout_p,
            freeze_backbone=freeze_backbone,
            pretrained=pretrained
        )
    elif model_name == 'TumorNet34Bayes':
        model = TumorNet34Bayes(
            dropout_p=dropout_p,
            num_classes=num_classes
        )
    else:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available models: ['BaselineResNet34', 'TumorNet34Bayes']"
        )
    
    return model


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device,
    strict: bool = True
) -> dict:
    """
    Load model weights from checkpoint
    
    Args:
        model: Model instance to load weights into
        checkpoint_path: Path to checkpoint file
        device: Device to load checkpoint onto
        strict: Whether to strictly enforce that keys match
        
    Returns:
        Checkpoint dictionary containing metadata (epoch, metrics, etc.)
        
    Raises:
        FileNotFoundError: If checkpoint file doesn't exist
    """
    checkpoint_path = Path(checkpoint_path)
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'], strict=strict)
        epoch = checkpoint.get('epoch', 'unknown')
        return {'epoch': epoch, 'checkpoint': checkpoint}
    else:
        # Direct state dict
        model.load_state_dict(checkpoint, strict=strict)
        return {'epoch': 'unknown', 'checkpoint': checkpoint}


def is_bayesian_model(model_name: str) -> bool:
    """
    Check if model name corresponds to a Bayesian model
    
    Args:
        model_name: Name of the model
        
    Returns:
        True if model is Bayesian, False otherwise
    """
    return 'bayes' in model_name.lower()
