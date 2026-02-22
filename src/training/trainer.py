"""
Trainer class for brain tumor classification

Handles complete training loop with:
- Model training and validation
- Loss computation (Focal or Bayesian)
- Metric tracking
- Checkpointing
- Early stopping
- Mixed precision training
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
from typing import Dict, Optional, Tuple
from tqdm import tqdm

from .losses import FocalLoss, BayesianLoss, WeightedBCELoss, create_loss_function
from ..evaluation import compute_metrics, EarlyStoppingAUC
from ..utils import setup_logger, save_checkpoint


class Trainer:
    """
    Training manager for brain tumor classification
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Configuration dictionary
        device: Torch device
        logger: Optional logger instance
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        config: Dict,
        device: str = 'cpu',
        logger=None
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.logger = logger or setup_logger()
        
        # Training config
        self.epochs = config['training']['epochs']
        self.use_amp = config['training'].get('use_amp', True)
        
        # Setup optimizer
        self.optimizer = self._setup_optimizer()
        
        # Setup scheduler
        self.scheduler = self._setup_scheduler()
        
        # Setup loss function
        self.criterion, self.is_bayesian = self._setup_loss()
        
        # Mixed precision scaler
        self.scaler = GradScaler(enabled=self.use_amp)
        
        # Early stopping
        early_stop_config = config['training']['early_stopping']
        self.early_stopping = EarlyStoppingAUC(
            patience=early_stop_config['patience'],
            min_delta=early_stop_config['min_delta'],
            mode=early_stop_config['mode']
        )
        
        # Tracking
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_auc': [],
            'learning_rate': []
        }
        
        self.best_auc = -1.0
        
        # Checkpoint directory
        self.checkpoint_dir = Path(config['paths']['checkpoints_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info("Trainer initialized")
        self.logger.info(f"Model: {config['model']['name']}")
        self.logger.info(f"Device: {device}")
        self.logger.info(f"Mixed Precision: {self.use_amp}")
        self.logger.info(f"Optimizer: {config['training']['optimizer']}")
    
    def _setup_optimizer(self):
        """Setup optimizer"""
        config = self.config['training']
        opt_name = config['optimizer']
        lr = config['learning_rate']
        weight_decay = config['weight_decay']
        
        if opt_name == 'AdamW':
            return optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif opt_name == 'Adam':
            return optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif opt_name == 'SGD':
            return optim.SGD(self.model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
        else:
            raise ValueError(f"Unknown optimizer: {opt_name}")
    
    def _setup_scheduler(self):
        """Setup learning rate scheduler"""
        config = self.config['training']['scheduler']
        sched_type = config['type']
        
        if sched_type == 'CosineAnnealingWarmRestarts':
            return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=config['T_0'],
                T_mult=config.get('T_mult', 2),
                eta_min=config.get('eta_min', 1e-6)
            )
        elif sched_type == 'CosineAnnealing':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.epochs,
                eta_min=config.get('eta_min', 1e-6)
            )
        elif sched_type == 'ReduceLROnPlateau':
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=3
            )
        else:
            return None
    
    def _setup_loss(self) -> Tuple:
        """Setup loss function"""
        loss_config = self.config['training']['loss']
        loss_type = loss_config['type']
        
        focal = FocalLoss(
            alpha=loss_config.get('focal_alpha', 1.0),
            gamma=loss_config.get('focal_gamma', 2.0),
            reduction='mean'
        )
        
        if loss_type == 'bayesian':
            bayesian_loss = BayesianLoss(
                task_loss_fn=focal,
                kl_weight=loss_config.get('kl_weight', 1e-5)
            )
            return bayesian_loss, True
        else:
            return focal, False
    
    def train_epoch(self, epoch: int) -> float:
        """Training epoch"""
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}/{self.epochs} [Train]')
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            self.optimizer.zero_grad(set_to_none=True)
            
            with autocast(enabled=self.use_amp):
                if self.is_bayesian:
                    logits, logvar, kl = self.model(inputs)
                    loss, loss_dict = self.criterion(logits, logvar, kl, targets)
                else:
                    logits = self.model(inputs)
                    loss = self.criterion(logits, targets)
            
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            total_loss += loss.item() * inputs.size(0)
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(self.train_loader.dataset)
        return avg_loss
    
    @torch.no_grad()
    def validate(self, epoch: int) -> Tuple[float, Dict[str, float]]:
        """Validation epoch"""
        self.model.eval()
        total_loss = 0.0
        all_probs = []
        all_labels = []
        
        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch}/{self.epochs} [Val]')
        
        for inputs, targets in pbar:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            with autocast(enabled=self.use_amp):
                if self.is_bayesian:
                    logits, logvar, kl = self.model(inputs)
                    loss, _ = self.criterion(logits, logvar, kl, targets)
                else:
                    logits = self.model(inputs)
                    loss = self.criterion(logits, targets)
            
            total_loss += loss.item() * inputs.size(0)
            
            # Collect predictions
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            all_probs.extend(probs.tolist())
            all_labels.extend(targets.cpu().numpy().ravel().tolist())
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(self.val_loader.dataset)
        
        # Compute metrics
        metrics = compute_metrics(
            np.array(all_labels),
            np.array(all_probs),
            threshold=0.5
        )
        
        return avg_loss, metrics
    
    def train(self) -> Dict:
        """
        Complete training loop
        
        Returns:
            Training history dictionary
        """
        self.logger.info("\n" + "="*70)
        self.logger.info("Starting Training")
        self.logger.info("="*70)
        
        start_time = time.time()
        
        for epoch in range(1, self.epochs + 1):
            # Training
            train_loss = self.train_epoch(epoch)
            
            # Validation
            val_loss, val_metrics = self.validate(epoch)
            val_auc = val_metrics['roc_auc']
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_auc'].append(val_auc)
            self.history['learning_rate'].append(current_lr)
            
            # Log metrics
            self.logger.info(f"\nEpoch {epoch}/{self.epochs}")
            self.logger.info(f"  Train Loss: {train_loss:.4f}")
            self.logger.info(f"  Val Loss:   {val_loss:.4f}")
            self.logger.info(f"  Val AUC:    {val_auc:.4f}")
            self.logger.info(f"  Val Acc:    {val_metrics['accuracy']:.4f}")
            self.logger.info(f"  Val F1:     {val_metrics['f1_score']:.4f}")
            self.logger.info(f"  LR:         {current_lr:.2e}")
            
            # Save best model
            if val_auc > self.best_auc:
                self.best_auc = val_auc
                best_path = self.checkpoint_dir / f"{self.config['experiment_name']}_best.pth"
                torch.save(self.model.state_dict(), best_path)
                self.logger.info(f"  ✓ Saved best model (AUC: {val_auc:.4f})")
            
            # Update scheduler
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_auc)
                else:
                    self.scheduler.step(epoch)
            
            # Early stopping
            self.early_stopping.step(val_auc, epoch)
            if self.early_stopping.should_stop:
                self.logger.info(f"\n⏹️  Early stopping triggered at epoch {epoch}")
                break
        
        # Save final model
        final_path = self.checkpoint_dir / f"{self.config['experiment_name']}_last.pth"
        torch.save(self.model.state_dict(), final_path)
        
        total_time = time.time() - start_time
        self.logger.info("\n" + "="*70)
        self.logger.info("Training Complete")
        self.logger.info(f"Total Time: {total_time/60:.2f} minutes")
        self.logger.info(f"Best Val AUC: {self.best_auc:.4f}")
        self.logger.info("="*70)
        
        return self.history
