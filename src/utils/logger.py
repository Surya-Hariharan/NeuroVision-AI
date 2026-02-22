"""
Logging, checkpointing, and experiment tracking utilities

Provides utilities for:
    - Structured logging to file and console
    - Model checkpoint saving/loading
    - Experiment configuration and results saving
    - Training history tracking
"""

import os
import json
import logging
import torch
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional


def setup_logger(
    name: str = 'neurovision',
    log_dir: str = 'experiments',
    log_file: Optional[str] = None,
    level: int = logging.INFO
) -> logging.Logger:
    """
    Setup logger with file and console handlers
    
    Creates a logger that writes to both console and log file.
    
    Args:
        name: Logger name
        log_dir: Directory to save log files
        log_file: Specific log filename (optional, auto-generated if None)
        level: Logging level (default: INFO)
        
    Returns:
        Configured logger instance
    """
    # Create log directory
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers to avoid duplicates
    logger.handlers = []
    
    # Determine log file name
    if log_file is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = f'train_{timestamp}.log'
    
    log_path = log_dir / log_file
    
    # File handler
    fh = logging.FileHandler(log_path)
    fh.setLevel(level)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(level)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    # Add handlers
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    logger.info(f"Logger initialized. Log file: {log_path}")
    
    return logger


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    epoch: int,
    metrics: Dict[str, float],
    save_path: str,
    is_best: bool = False
):
    """
    Save training checkpoint with all necessary state
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        scheduler: Learning rate scheduler (optional)
        epoch: Current epoch number
        metrics: Dictionary of current metrics
        save_path: Path to save checkpoint
        is_best: Whether this is the best model so far
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'metrics': metrics,
        'timestamp': datetime.now().isoformat()
    }
    
    torch.save(checkpoint, save_path)
    
    # Also save as best if flagged
    if is_best:
        best_path = save_path.parent / f'best_{save_path.name}'
        torch.save(checkpoint, best_path)
        print(f"✓ Best checkpoint saved: {best_path}")
    
    print(f"✓ Checkpoint saved: {save_path} (epoch {epoch})")


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    device: str = 'cpu'
) -> tuple:
    """
    Load training checkpoint and restore state
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: PyTorch model
        optimizer: Optimizer (optional, for resuming training)
        scheduler: LR scheduler (optional, for resuming training)
        device: Device to load checkpoint to
        
    Returns:
        Tuple of (epoch, metrics) from checkpoint
    """
    checkpoint_path = Path(checkpoint_path)
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Load optimizer state if provided
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # Load scheduler state if provided
    if scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    metrics = checkpoint.get('metrics', {})
    
    print(f"✓ Checkpoint loaded from epoch {epoch}")
    print(f"  Metrics: {metrics}")
    
    return epoch, metrics


def save_metrics(
    metrics: Dict[str, Any],
    save_path: str
):
    """
    Save metrics dictionary to JSON file
    
    Args:
        metrics: Dictionary of metrics to save
        save_path: Path to save JSON file
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert any numpy/torch values to Python types
    serializable_metrics = {}
    for key, value in metrics.items():
        if hasattr(value, 'item'):
            serializable_metrics[key] = value.item()
        elif isinstance(value, (list, tuple)):
            serializable_metrics[key] = [v.item() if hasattr(v, 'item') else v for v in value]
        else:
            serializable_metrics[key] = value
    
    with open(save_path, 'w') as f:
        json.dump(serializable_metrics, f, indent=2)
    
    print(f"✓ Metrics saved: {save_path}")


def load_metrics(
    metrics_path: str
) -> Dict[str, Any]:
    """
    Load metrics from JSON file
    
    Args:
        metrics_path: Path to metrics JSON file
        
    Returns:
        Dictionary of metrics
    """
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    return metrics


def save_experiment(
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    save_dir: str = 'experiments',
    experiment_name: Optional[str] = None
) -> Path:
    """
    Save complete experiment configuration and results
    
    Creates a timestamped directory with config, metrics, and metadata.
    
    Args:
        config: Experiment configuration dictionary
        metrics: Final evaluation metrics
        save_dir: Base directory for experiments
        experiment_name: Optional experiment name (uses config if not provided)
        
    Returns:
        Path to experiment directory
    """
    # Determine experiment name
    if experiment_name is None:
        experiment_name = config.get('experiment_name', 'experiment')
    
    # Create unique experiment directory with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_dir = Path(save_dir) / f'{experiment_name}_{timestamp}'
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # Save configuration
    config_path = exp_dir / 'config.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    # Save metrics
    metrics_path = exp_dir / 'metrics.json'
    save_metrics(metrics, str(metrics_path))
    
    # Save metadata
    metadata = {
        'experiment_name': experiment_name,
        'timestamp': timestamp,
        'saved_at': datetime.now().isoformat()
    }
    metadata_path = exp_dir / 'metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n✓ Experiment saved to: {exp_dir}")
    print(f"  - Config: {config_path.name}")
    print(f"  - Metrics: {metrics_path.name}")
    print(f"  - Metadata: {metadata_path.name}")
    
    return exp_dir


class TensorBoardLogger:
    """
    Simple TensorBoard logger wrapper (optional)
    
    Provides basic logging to TensorBoard for visualization.
    Only imported/used if tensorboard is installed.
    """
    
    def __init__(self, log_dir: str):
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir)
            self.enabled = True
        except ImportError:
            print("TensorBoard not installed. Skipping TensorBoard logging.")
            self.writer = None
            self.enabled = False
    
    def log_scalar(self, tag: str, value: float, step: int):
        """Log scalar value"""
        if self.enabled:
            self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, main_tag: str, tag_scalar_dict: Dict[str, float], step: int):
        """Log multiple scalars"""
        if self.enabled:
            self.writer.add_scalars(main_tag, tag_scalar_dict, step)
    
    def close(self):
        """Close writer"""
        if self.enabled:
            self.writer.close()
