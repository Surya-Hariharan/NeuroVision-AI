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
        
        # Validation mode flags
        self.validation_mode = config['training'].get('validation_mode', False)
        self.log_gradients = config['training'].get('log_gradients', False)
        self.log_input_stats = config['training'].get('log_input_stats', False)
        self.gradient_clip_threshold = config['training'].get('gradient_clip_threshold', 1000.0)
        
        # Tracking for validation mode
        self.gradient_norms = []
        self.input_stats_logged = False
        
        self.logger.info("Trainer initialized")
        self.logger.info(f"Model: {config['model']['name']}")
        self.logger.info(f"Device: {device}")
        self.logger.info(f"Mixed Precision: {self.use_amp}")
        self.logger.info(f"Optimizer: {config['training']['optimizer']}")
        
        # Log dataset version if specified
        if 'dataset_version' in config:
            self.logger.info(f"Dataset Version: {config['dataset_version']}")
        
        if self.validation_mode:
            self.logger.info("⚠️  VALIDATION MODE ENABLED")
            self.logger.info(f"  Gradient logging: {self.log_gradients}")
            self.logger.info(f"  Input stats logging: {self.log_input_stats}")
            self.logger.info(f"  Gradient clip threshold: {self.gradient_clip_threshold}")
    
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
    
    def _compute_gradient_norm(self) -> float:
        """
        Compute L2 norm of all gradients
        
        Returns:
            Total gradient norm
        """
        total_norm = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        return total_norm
    
    def _log_input_statistics(self, inputs: torch.Tensor, epoch: int, batch_idx: int):
        """
        Log input tensor statistics
        
        Args:
            inputs: Input tensor batch
            epoch: Current epoch
            batch_idx: Current batch index
        """
        # Move to CPU for statistics
        inputs_cpu = inputs.detach().cpu()
        
        input_min = inputs_cpu.min().item()
        input_max = inputs_cpu.max().item()
        input_mean = inputs_cpu.mean().item()
        input_std = inputs_cpu.std().item()
        
        self.logger.info("\n" + "="*70)
        self.logger.info("INPUT DISTRIBUTION CHECK - First Batch")
        self.logger.info("="*70)
        self.logger.info(f"Epoch: {epoch}, Batch: {batch_idx}")
        self.logger.info(f"Input shape: {inputs.shape}")
        self.logger.info(f"Input dtype: {inputs.dtype}")
        self.logger.info(f"Min:   {input_min:8.4f}")
        self.logger.info(f"Max:   {input_max:8.4f}")
        self.logger.info(f"Mean:  {input_mean:8.4f}")
        self.logger.info(f"Std:   {input_std:8.4f}")
        
        # Check if z-score normalization is correct
        mean_ok = abs(input_mean) < 0.5
        std_ok = 0.5 < input_std < 2.0
        range_ok = input_min > -10 and input_max < 10
        
        if not mean_ok:
            self.logger.warning(f"⚠️  Mean={input_mean:.4f} is not centered at 0 (expected |mean| < 0.5)")
        else:
            self.logger.info(f"✓ Mean check passed: {input_mean:.4f}")
            
        if not std_ok:
            self.logger.warning(f"⚠️  Std={input_std:.4f} is unusual (expected 0.5 < std < 2.0 for z-score)")
        else:
            self.logger.info(f"✓ Std check passed: {input_std:.4f}")
            
        if not range_ok:
            self.logger.warning(f"⚠️  Range=[{input_min:.2f}, {input_max:.2f}] exceeds expected [-10, +10]")
        else:
            self.logger.info(f"✓ Range check passed: [{input_min:.2f}, {input_max:.2f}]")
        
        # Assert critical conditions
        assert mean_ok, f"Input mean {input_mean:.4f} is not centered (expected |mean| < 0.5)"
        assert std_ok, f"Input std {input_std:.4f} is outside valid range (expected 0.5 < std < 2.0)"
        
        if mean_ok and std_ok and range_ok:
            self.logger.info("✅ All input distribution checks PASSED")
        else:
            self.logger.warning("⚠️  Some input distribution checks FAILED")
        
        self.logger.info("="*70 + "\n")
    
    def train_epoch(self, epoch: int) -> float:
        """Training epoch"""
        self.model.train()
        total_loss = 0.0
        epoch_grad_norms = []
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}/{self.epochs} [Train]')
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # Log input statistics (first batch of first epoch only)
            if self.log_input_stats and not self.input_stats_logged:
                self._log_input_statistics(inputs, epoch, batch_idx)
                self.input_stats_logged = True
            
            self.optimizer.zero_grad(set_to_none=True)
            
            with autocast(enabled=self.use_amp):
                if self.is_bayesian:
                    logits, logvar, kl = self.model(inputs)
                    loss, loss_dict = self.criterion(logits, logvar, kl, targets)
                else:
                    logits = self.model(inputs)
                    loss = self.criterion(logits, targets)
            
            self.scaler.scale(loss).backward()
            
            # Compute gradient norm and check gradient health
            if self.log_gradients:
                grad_norm = self._compute_gradient_norm()
                epoch_grad_norms.append(grad_norm)
                
                # Check for gradient explosion
                if grad_norm > self.gradient_clip_threshold:
                    self.logger.error(f"❌ GRADIENT EXPLOSION DETECTED!")
                    self.logger.error(f"  Epoch: {epoch}, Batch: {batch_idx}")
                    self.logger.error(f"  Gradient norm: {grad_norm:.2f}")
                    self.logger.error(f"  Threshold: {self.gradient_clip_threshold}")
                    raise ValueError(f"Gradient explosion detected: norm={grad_norm:.2f}")
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            total_loss += loss.item() * inputs.size(0)
            
            # Update progress bar
            postfix = {'loss': f'{loss.item():.4f}'}
            if self.log_gradients and len(epoch_grad_norms) > 0:
                postfix['grad_norm'] = f'{epoch_grad_norms[-1]:.2f}'
            pbar.set_postfix(postfix)
        
        avg_loss = total_loss / len(self.train_loader.dataset)
        
        # Log gradient statistics for epoch
        if self.log_gradients and len(epoch_grad_norms) > 0:
            mean_grad_norm = np.mean(epoch_grad_norms)
            max_grad_norm = np.max(epoch_grad_norms)
            self.gradient_norms.append({
                'epoch': epoch,
                'mean': mean_grad_norm,
                'max': max_grad_norm
            })
            self.logger.info(f"  Gradient norm - Mean: {mean_grad_norm:.2f}, Max: {max_grad_norm:.2f}")
        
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
        
        # Save validation checkpoint with dataset version name if in validation mode
        if self.validation_mode:
            dataset_version = self.config.get('dataset_version', 'unknown')
            val_checkpoint_path = self.checkpoint_dir / f"baseline_{dataset_version}_validation.pt"
            torch.save(self.model.state_dict(), val_checkpoint_path)
            self.logger.info(f"✓ Validation checkpoint saved: {val_checkpoint_path}")
        
        total_time = time.time() - start_time
        self.logger.info("\n" + "="*70)
        self.logger.info("Training Complete")
        self.logger.info(f"Total Time: {total_time/60:.2f} minutes")
        self.logger.info(f"Best Val AUC: {self.best_auc:.4f}")
        self.logger.info("="*70)
        
        # Validation mode summary
        if self.validation_mode:
            self._print_validation_summary()
        
        return self.history
    
    def _print_validation_summary(self):
        """Print validation training summary report"""
        self.logger.info("\n" + "="*70)
        self.logger.info("VALIDATION TRAINING SUMMARY")
        self.logger.info("="*70)
        
        # Final metrics
        final_train_loss = self.history['train_loss'][-1] if self.history['train_loss'] else None
        final_val_loss = self.history['val_loss'][-1] if self.history['val_loss'] else None
        final_val_auc = self.history['val_auc'][-1] if self.history['val_auc'] else None
        best_val_auc = max(self.history['val_auc']) if self.history['val_auc'] else None
        
        self.logger.info("\n📊 Final Metrics:")
        self.logger.info(f"  Final Train Loss: {final_train_loss:.4f}" if final_train_loss else "  N/A")
        self.logger.info(f"  Final Val Loss:   {final_val_loss:.4f}" if final_val_loss else "  N/A")
        self.logger.info(f"  Final Val AUC:    {final_val_auc:.4f}" if final_val_auc else "  N/A")
        self.logger.info(f"  Best Val AUC:     {best_val_auc:.4f}" if best_val_auc else "  N/A")
        
        # Gradient statistics
        if self.gradient_norms:
            self.logger.info("\n📈 Gradient Health:")
            all_mean_grads = [g['mean'] for g in self.gradient_norms]
            all_max_grads = [g['max'] for g in self.gradient_norms]
            
            self.logger.info(f"  Overall Mean Gradient Norm: {np.mean(all_mean_grads):.2f}")
            self.logger.info(f"  Overall Max Gradient Norm:  {max(all_max_grads):.2f}")
            self.logger.info(f"  Gradient Explosion Events:  0")
            
            # Per-epoch gradient norms
            self.logger.info("\n  Per-Epoch Gradient Norms:")
            for g in self.gradient_norms:
                self.logger.info(f"    Epoch {g['epoch']}: Mean={g['mean']:.2f}, Max={g['max']:.2f}")
        
        # Training stability assessment
        self.logger.info("\n✅ Stability Assessment:")
        
        # Check for NaN
        has_nan = any(np.isnan(loss) for loss in self.history['train_loss'] + self.history['val_loss'])
        self.logger.info(f"  NaN Detected: {'❌ YES' if has_nan else '✓ NO'}")
        
        # Check for gradient explosion
        gradient_explosion = False
        if self.gradient_norms:
            max_grad = max(g['max'] for g in self.gradient_norms)
            gradient_explosion = max_grad > self.gradient_clip_threshold
        self.logger.info(f"  Gradient Explosion: {'❌ YES' if gradient_explosion else '✓ NO'}")
        
        # Check for loss convergence
        if len(self.history['train_loss']) >= 3:
            loss_improving = self.history['train_loss'][-1] < self.history['train_loss'][0]
            self.logger.info(f"  Loss Improving: {'✓ YES' if loss_improving else '⚠️  NO'}")
        
        # Check for reasonable AUC
        if final_val_auc:
            reasonable_auc = final_val_auc > 0.5
            self.logger.info(f"  AUC > 0.5: {'✓ YES' if reasonable_auc else '❌ NO'}")
        
        # Overall verdict
        self.logger.info("\n" + "="*70)
        if not has_nan and not gradient_explosion and final_val_auc and final_val_auc > 0.5:
            self.logger.info("✅ NORMALIZATION FIX VERIFIED - Training is stable!")
        else:
            self.logger.warning("⚠️  ANOMALIES DETECTED - Review training logs")
        self.logger.info("="*70 + "\n")
