"""
Main training script for brain tumor classification

Trains baseline or Bayesian ResNet34 models with configurable hyperparameters.
Supports reproducible training with seed control and comprehensive logging.

Usage:
    python -m src.training.train --config configs/baseline.yaml
    python -m src.training.train --config configs/default.yaml  # Bayesian model
"""

import os
import sys
import argparse
from pathlib import Path
import torch
import torch.nn as nn

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.config import load_config
from src.data import create_dataloaders, get_train_transforms, get_val_transforms
from src.models import BaselineResNet34, TumorNet34Bayes
from src.training.trainer import Trainer
from src.training.losses import create_loss_function, compute_pos_weight
from src.utils.seed import set_seed
from src.utils.logger import setup_logger


def main(args):
    """
    Main training function
    
    Args:
        args: Command line arguments
    """
    # Load configuration
    print(f"Loading config from: {args.config}")
    config = load_config(args.config)
    print(f"Experiment: {config.experiment_name}")
    print(f"Model: {config.model_name}")
    
    # Set random seed for reproducibility
    set_seed(config.seed)
    print(f"Random seed set to: {config.seed}")
    
    # Create directories
    config.create_directories()
    
    # Setup logger
    logger = setup_logger(
        name=config.experiment_name,
        log_dir=config.logs_dir,
        log_file=f"{config.experiment_name}.log"
    )
    logger.info(f"Starting experiment: {config.experiment_name}")
    logger.info(f"Configuration loaded from: {args.config}")
    
    # Device setup
    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    if device.type == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA version: {torch.version.cuda}")
    
    # Create data transforms
    img_size = config.get('data.img_size', 224)
    train_transform = get_train_transforms(img_size=img_size)
    val_transform = get_val_transforms(img_size=img_size)
    
    # Build file paths
    data_root = Path(config.data_root)
    train_data_path = data_root / config['data']['train_data']
    train_labels_path = data_root / config['data']['train_labels']
    val_data_path = data_root / config['data']['val_data']
    val_labels_path = data_root / config['data']['val_labels']
    
    logger.info("Loading datasets...")
    logger.info(f"  Train data: {train_data_path}")
    logger.info(f"  Val data: {val_data_path}")
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        train_data_path=str(train_data_path),
        train_labels_path=str(train_labels_path),
        val_data_path=str(val_data_path),
        val_labels_path=str(val_labels_path),
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        train_transform=train_transform,
        val_transform=val_transform,
        pin_memory=(device.type == 'cuda')
    )
    
    # Create model
    logger.info(f"Creating model: {config.model_name}")
    
    if config.model_name == 'BaselineResNet34':
        model = BaselineResNet34(
            in_channels=3,
            num_classes=config['model']['num_classes'],
            dropout_p=config['model']['dropout_p'],
            freeze_backbone=config['model'].get('freeze_backbone', False),
            pretrained=True
        )
    elif config.model_name == 'TumorNet34Bayes':
        model = TumorNet34Bayes(
            dropout_p=config['model']['dropout_p'],
            num_classes=config['model']['num_classes']
        )
    else:
        raise ValueError(f"Unknown model: {config.model_name}")
    
    model = model.to(device)
    logger.info(f"Model created with {model.get_num_params():,} trainable parameters")
    
    # Create trainer
    logger.info("Initializing trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config.config,
        device=str(device),
        logger=logger
    )
    
    # Train model
    logger.info("Starting training...")
    logger.info(f"  Epochs: {config.epochs}")
    logger.info(f"  Batch size: {config.batch_size}")
    logger.info(f"  Learning rate: {config.learning_rate}")
    logger.info(f"  Mixed precision: {config.get('training.use_amp', True)}")
    
    try:
        history = trainer.train()
        
        logger.info("Training completed successfully!")
        logger.info(f"Best validation AUC: {trainer.best_auc:.4f}")
        logger.info(f"Best model saved to: {trainer.checkpoint_dir}")
        
        return history
        
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
        return None
    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        raise


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Train brain tumor classification model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to YAML configuration file'
    )
    
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume training from'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (cuda or cpu). Overrides config.'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed. Overrides config.'
    )
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    
    # Override config with command line args if provided
    config = load_config(args.config)
    
    if args.device is not None:
        config.config['device'] = args.device
    
    if args.seed is not None:
        config.config['seed'] = args.seed
    
    # Run training
    history = main(args)
    
    if history is not None:
        print("\n" + "="*50)
        print("Training Summary:")
        print("="*50)
        print(f"Final training loss: {history['train_loss'][-1]:.4f}")
        print(f"Final validation loss: {history['val_loss'][-1]:.4f}")
        print(f"Best validation AUC: {max(history['val_auc']):.4f}")
        print("="*50)
