"""
Focal Loss for Addressing Class Imbalance

Focal loss down-weights easy examples and focuses training on hard negatives.
This is particularly useful in medical imaging where tumor cases may be rare.

Reference:
    Lin et al. "Focal Loss for Dense Object Detection" (2017)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for Binary Classification
    
    FL(p_t) = -α(1-p_t)^γ * log(p_t)
    
    Where:
        p_t = p if y=1, else 1-p
        α = class balancing weight
        γ = focusing parameter (higher = more focus on hard examples)
    
    Args:
        alpha: Weighting factor in range [0, 1] to balance positive/negative examples
        gamma: Focusing parameter (0 = cross entropy, higher = more focus on hard)
        reduction: Reduction method ('mean', 'sum', or 'none')
        
    Input:
        logits: Raw model outputs (B, C) before sigmoid
        targets: Ground truth labels (B, C) in {0, 1}
        
    Output:
        Focal loss value
    """
    
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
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
            Focal loss scalar (if reduction != 'none')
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


class BayesianLoss(nn.Module):
    """
    Combined loss for Bayesian neural networks
    
    Combines:
        1. Task loss (e.g., Focal Loss)
        2. Aleatoric uncertainty term (data uncertainty)
        3. KL divergence term (epistemic uncertainty, model complexity)
        
    Total Loss = uncertainty_scale * task_loss + aleatoric_penalty + kl_weight * KL
    
    Where uncertainty_scale = exp(-logvar) and aleatoric_penalty = logvar.mean()
    encourages the model to be confident when correct.
    
    Args:
        task_loss_fn: Base task loss (e.g., FocalLoss)
        kl_weight: Weight for KL divergence term
    """
    
    def __init__(self, task_loss_fn, kl_weight=1e-5):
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
            total_loss: Combined loss
            loss_dict: Dictionary with individual loss components
        """
        # Clamp log-variance for numerical stability
        logvar = logvar.clamp(min=-5, max=5)
        
        # Compute uncertainty scale
        uncertainty_scale = torch.exp(-logvar)
        
        # Task loss weighted by inverse uncertainty
        task_loss = self.task_loss_fn(logits, targets)
        weighted_task_loss = (uncertainty_scale * task_loss).mean()
        
        # Aleatoric uncertainty regularization
        # Penalizes overconfident predictions (low variance)
        aleatoric_penalty = logvar.mean()
        
        # KL divergence for epistemic uncertainty
        kl_loss = self.kl_weight * kl_divergence
        
        # Total loss
        total_loss = weighted_task_loss + aleatoric_penalty + kl_loss
        
        # Return components for logging
        loss_dict = {
            'total_loss': total_loss.item(),
            'task_loss': task_loss.item(),
            'weighted_task_loss': weighted_task_loss.item(),
            'aleatoric_penalty': aleatoric_penalty.item(),
            'kl_loss': kl_loss.item(),
            'mean_logvar': logvar.mean().item(),
        }
        
        return total_loss, loss_dict
