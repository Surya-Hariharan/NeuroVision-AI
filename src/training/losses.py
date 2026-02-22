"""
Loss functions for brain tumor classification

Includes:
    - Focal Loss for class imbalance
    - Class-weighted BCE Loss
    - Bayesian Loss for uncertainty quantification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for Binary Classification with Class Imbalance
    
    FL(p_t) = -α(1-p_t)^γ * log(p_t)
    
    Down-weights easy examples and focuses training on hard negatives.
    Particularly useful in medical imaging where positive cases may be rare.
    
    Reference:
        Lin et al. "Focal Loss for Dense Object Detection" (2017)
    
    Args:
        alpha: Weighting factor for positive class (default: 1.0)
        gamma: Focusing parameter (higher = more focus on hard examples)
        reduction: Reduction method ('mean', 'sum', or 'none')
    """
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
    
    def forward(self, logits, targets):
        """
        Compute focal loss
        
        Args:
            logits: Model predictions before sigmoid (B, 1) or (B,)
            targets: Ground truth labels (B, 1) or (B,)
            
        Returns:
            Focal loss value
        """
        # Binary cross entropy
        bce_loss = self.bce(logits, targets)
        
        # Compute probability and focal weight
        pt = torch.exp(-bce_loss)  # p_t = exp(-BCE)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        
        # Apply focal weight
        focal_loss = focal_weight * bce_loss
        
        # Apply reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class WeightedBCELoss(nn.Module):
    """
    Class-weighted Binary Cross Entropy Loss
    
    Addresses class imbalance by weighting positive/negative samples.
    
    Args:
        pos_weight: Weight for positive class (default: None, auto-computed)
        reduction: Reduction method ('mean', 'sum', or 'none')
    """
    
    def __init__(self, pos_weight: float = None, reduction: str = 'mean'):
        super().__init__()
        self.pos_weight = pos_weight
        self.reduction = reduction
    
    def forward(self, logits, targets):
        """
        Compute weighted BCE loss
        
        Args:
            logits: Model predictions before sigmoid (B, 1) or (B,)
            targets: Ground truth labels (B, 1) or (B,)
            
        Returns:
            Weighted BCE loss value
        """
        if self.pos_weight is not None:
            # Use provided pos_weight
            pos_weight = torch.tensor([self.pos_weight], device=logits.device)
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction=self.reduction)
        else:
            # Standard BCE without weighting
            loss_fn = nn.BCEWithLogitsLoss(reduction=self.reduction)
        
        return loss_fn(logits, targets)


class BayesianLoss(nn.Module):
    """
    Combined loss for Bayesian neural networks
    
    Combines:
        1. Task loss (e.g., Focal Loss or BCE)
        2. Aleatoric uncertainty term (data uncertainty)
        3. KL divergence term (epistemic uncertainty, weight regularization)
        
    Total Loss = uncertainty_weighted_task_loss + aleatoric_penalty + kl_weight * KL
    
    Where:
        - uncertainty_weighted_task_loss = exp(-logvar) * task_loss
        - aleatoric_penalty = logvar.mean()
        
    This encourages the model to be confident when correct and uncertain when unsure.
    
    Args:
        task_loss_fn: Base task loss function (FocalLoss, BCE, etc.)
        kl_weight: Weight for KL divergence term (default: 1e-5)
    """
    
    def __init__(self, task_loss_fn: nn.Module, kl_weight: float = 1e-5):
        super().__init__()
        self.task_loss_fn = task_loss_fn
        self.kl_weight = kl_weight
    
    def forward(self, logits, logvar, kl_divergence, targets):
        """
        Compute combined Bayesian loss
        
        Args:
            logits: Model predictions (B, 1)
            logvar: Predicted log-variance for aleatoric uncertainty (B, 1)
            kl_divergence: KL divergence from Bayesian layers (scalar)
            targets: Ground truth labels (B, 1)
            
        Returns:
            total_loss: Combined loss scalar
            loss_dict: Dictionary with individual loss components for logging
        """
        # Clamp log-variance for numerical stability
        logvar = logvar.clamp(min=-5, max=5)
        
        # Compute uncertainty scale: exp(-log_var) = 1 / variance
        uncertainty_scale = torch.exp(-logvar)
        
        # Task loss weighted by inverse uncertainty
        # High uncertainty (high variance) → low weight
        # Low uncertainty (low variance) → high weight
        task_loss = self.task_loss_fn(logits, targets)
        
        if task_loss.dim() == 0:
            # If task_loss is already reduced to scalar
            weighted_task_loss = (uncertainty_scale.mean() * task_loss)
        else:
            # If task_loss is per-sample
            weighted_task_loss = (uncertainty_scale * task_loss).mean()
        
        # Aleatoric uncertainty regularization
        # Penalizes overconfident predictions (too low variance)
        aleatoric_penalty = logvar.mean()
        
        # KL divergence for epistemic uncertainty regularization
        kl_loss = self.kl_weight * kl_divergence
        
        # Total loss
        total_loss = weighted_task_loss + aleatoric_penalty + kl_loss
        
        # Return components for logging
        loss_dict = {
            'total_loss': total_loss.item(),
            'task_loss': task_loss.mean().item() if task_loss.dim() > 0 else task_loss.item(),
            'weighted_task_loss': weighted_task_loss.item(),
            'aleatoric_penalty': aleatoric_penalty.item(),
            'kl_loss': kl_loss.item(),
            'mean_logvar': logvar.mean().item(),
        }
        
        return total_loss, loss_dict


def create_loss_function(
    loss_type: str = 'focal',
    focal_alpha: float = 1.0,
    focal_gamma: float = 2.0,
    pos_weight: float = None,
    kl_weight: float = 1e-5,
    is_bayesian: bool = False
):
    """
    Factory function to create loss function based on configuration
    
    Args:
        loss_type: Type of loss ('focal', 'bce', 'weighted_bce')
        focal_alpha: Alpha parameter for focal loss
        focal_gamma: Gamma parameter for focal loss
        pos_weight: Positive class weight for weighted BCE
        kl_weight: KL divergence weight for Bayesian loss
        is_bayesian: Whether to wrap in BayesianLoss
        
    Returns:
        Loss function (or BayesianLoss wrapper if is_bayesian=True)
    """
    # Create base task loss
    if loss_type == 'focal':
        task_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma, reduction='mean')
    elif loss_type == 'weighted_bce':
        task_loss = WeightedBCELoss(pos_weight=pos_weight, reduction='mean')
    elif loss_type == 'bce':
        task_loss = nn.BCEWithLogitsLoss(reduction='mean')
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
    
    # Wrap in Bayesian loss if needed
    if is_bayesian:
        return BayesianLoss(task_loss, kl_weight=kl_weight)
    else:
        return task_loss


def compute_pos_weight(train_labels):
    """
    Compute positive class weight from training labels
    
    pos_weight = (number of negative samples) / (number of positive samples)
    
    Args:
        train_labels: Training labels array/tensor
        
    Returns:
        Positive class weight
    """
    if isinstance(train_labels, torch.Tensor):
        labels = train_labels.cpu().numpy()
    else:
        labels = train_labels
    
    n_pos = (labels == 1).sum()
    n_neg = (labels == 0).sum()
    
    if n_pos == 0:
        return 1.0
    
    pos_weight = n_neg / n_pos
    
    return float(pos_weight)
