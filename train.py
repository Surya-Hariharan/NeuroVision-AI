"""
Main training script for brain tumor classification

Usage:
    python train.py --config configs/default.yaml
    python train.py --config configs/baseline.yaml --device cuda:0
"""

import argparse
import yaml
import torch
import json
from pathlib import Path
from datetime import datetime

from src.models import TumorNet34Bayes, BaselineResNet34
from src.data import create_dataloaders
from src.training import Trainer
from src.utils import set_seed, setup_logger, save_experiment


def load_config(config_path: str) -> dict:
    """Load YAML configuration"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_model(config: dict, device: str):
    """Initialize model based on config"""
    model_name = config['model']['name']
    num_classes = config['model']['num_classes']
    pretrained = config['model']['pretrained']
    dropout_p = config['model'].get('dropout_p', 0.4)
    
    if model_name == 'TumorNet34Bayes':
        model = TumorNet34Bayes(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout_p=dropout_p
        )
    elif model_name == 'BaselineResNet34':
        model = BaselineResNet34(
            num_classes=num_classes,
            pretrained=pretrained
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model.to(device)


def main(args):
    """Main training function"""
    # Load configuration
    config = load_config(args.config)
    
    # Override device if provided
    if args.device:
        config['device'] = args.device
    
    device = config['device'] if torch.cuda.is_available() else 'cpu'
    
    # Set up experiment name with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"{config['experiment_name']}_{timestamp}"
    config['experiment_name'] = experiment_name
    
    # Setup logger
    log_dir = Path(config['paths']['logs_dir'])
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name=experiment_name,
        log_file=log_dir / f"{experiment_name}.log"
    )
    
    logger.info("="*70)
    logger.info(f"Experiment: {experiment_name}")
    logger.info(f"Config: {args.config}")
    logger.info("="*70)
    
    # Set random seed for reproducibility
    seed = config.get('seed', 42)
    deterministic = config.get('deterministic', True)
    set_seed(seed, deterministic)
    logger.info(f"Random seed: {seed} (deterministic={deterministic})")
    
    # Create data loaders
    logger.info("\nLoading data...")
    train_loader, val_loader = create_dataloaders(
        train_dir=config['data']['train_dir'],
        val_dir=config['data']['val_dir'],
        batch_size=config['training']['batch_size'],
        num_workers=config['training']['num_workers'],
        augment=config['augmentation']['enabled'],
        seed=seed
    )
    
    logger.info(f"  Train samples: {len(train_loader.dataset)}")
    logger.info(f"  Val samples:   {len(val_loader.dataset)}")
    logger.info(f"  Batch size:    {config['training']['batch_size']}")
    
    # Setup model
    logger.info("\nInitializing model...")
    model = setup_model(config, device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  Total parameters:     {total_params:,}")
    logger.info(f"  Trainable parameters: {trainable_params:,}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        logger=logger
    )
    
    # Train model
    history = trainer.train()
    
    # Save experiment results
    logger.info("\nSaving experiment results...")
    results_dir = Path(config['paths']['results_dir'])
    results_dir.mkdir(parents=True, exist_ok=True)
    
    experiment_data = {
        'config': config,
        'history': history,
        'best_val_auc': trainer.best_auc
    }
    
    save_experiment(
        config=config,
        metrics={'history': history, 'best_val_auc': trainer.best_auc},
        save_dir=results_dir / experiment_name
    )
    
    logger.info(f"✓ Results saved to: {results_dir / experiment_name}")
    logger.info("\nTraining pipeline completed successfully! ✨")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train brain tumor classification model')
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to configuration file (e.g., configs/default.yaml)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (e.g., cuda:0, cpu). Overrides config.'
    )
    
    args = parser.parse_args()
    main(args)
