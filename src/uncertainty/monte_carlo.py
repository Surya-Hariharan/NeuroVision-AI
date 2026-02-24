"""
Monte Carlo Dropout for Uncertainty Quantification

Uses multiple forward passes with dropout enabled at test time to estimate
epistemic (model) uncertainty and aleatoric (data) uncertainty.

Reference:
    Gal & Ghahramani "Dropout as a Bayesian Approximation" (2016)
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict


class MCDropoutInference:
    """
    Monte Carlo Dropout Inference for Uncertainty Estimation
    
    Performs multiple stochastic forward passes with dropout enabled
    to approximate Bayesian inference and quantify predictive uncertainty.
    
    Decomposes total uncertainty into:
        - Epistemic uncertainty: model uncertainty (variance across predictions)
        - Aleatoric uncertainty: data uncertainty (average predicted variance)
        - Total uncertainty: combined uncertainty
    
    Args:
        model: Neural network with dropout layers
        n_samples: Number of MC samples (forward passes)
        device: Torch device
    """
    
    def __init__(self, model: nn.Module, n_samples: int = 20, device: str = 'cpu'):
        self.model = model
        self.n_samples = n_samples
        self.device = device
    
    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Perform BATCHED MC Dropout inference (efficient single forward pass)
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            mean_prob: Mean predicted probability (B,)
            uncertainty_dict: Dictionary containing:
                - epistemic: Variance across predictions
                - aleatoric: Mean predicted variance
                - total: Combined uncertainty
                - std: Standard deviation of predictions
                - entropy: Predictive entropy
        """
        # Enable dropout, freeze BatchNorm
        self.model.train()
        self._freeze_batchnorm()
        
        batch_size = x.size(0)
        
        # BATCHED APPROACH: Repeat input for all MC samples
        # Shape: (B * n_samples, C, H, W)
        x_mc = x.repeat(self.n_samples, 1, 1, 1)
        
        # Single forward pass through all samples (efficient!)
        if hasattr(self.model, 'forward') and 'logvar' in str(self.model.forward.__code__.co_varnames):
            # Bayesian model with aleatoric uncertainty
            logits_mc, logvar_mc, _ = self.model(x_mc)
            probs_mc = torch.sigmoid(logits_mc)
            # Reshape: (n_samples, B, 1)
            probs_mc = probs_mc.view(self.n_samples, batch_size, -1)
            logvar_mc = logvar_mc.view(self.n_samples, batch_size, -1)
            aleatoric_vars = torch.exp(logvar_mc)
            aleatoric_uncertainty = aleatoric_vars.mean(dim=0).sqrt().squeeze(-1)  # (B,)
        else:
            # Standard model
            logits_mc = self.model(x_mc)
            probs_mc = torch.sigmoid(logits_mc)
            # Reshape: (n_samples, B, 1)
            probs_mc = probs_mc.view(self.n_samples, batch_size, -1)
            aleatoric_uncertainty = torch.zeros(batch_size, device=x.device)
        
        # Compute mean and epistemic uncertainty
        mean_prob = probs_mc.mean(dim=0).squeeze(-1)  # (B,)
        epistemic_uncertainty = probs_mc.std(dim=0).squeeze(-1)  # (B,)
        
        # Total uncertainty (via law of total variance)
        total_uncertainty = torch.sqrt(
            epistemic_uncertainty ** 2 + aleatoric_uncertainty ** 2 + 1e-8
        )
        
        # Compute predictive entropy (measure of uncertainty)
        # H[y|x] = -Σ p(y|x) log p(y|x)
        eps = 1e-8
        mean_prob_clamped = torch.clamp(mean_prob, eps, 1 - eps)
        entropy = -(mean_prob_clamped * torch.log(mean_prob_clamped) + 
                   (1 - mean_prob_clamped) * torch.log(1 - mean_prob_clamped))
        
        # Safety check: Ensure dropout is active
        if epistemic_uncertainty.max() < 1e-6:
            print("WARNING: MC Dropout epistemic uncertainty is near zero. Dropout may not be active!")
        
        uncertainty_dict = {
            'epistemic': epistemic_uncertainty,
            'aleatoric': aleatoric_uncertainty,
            'total': total_uncertainty,
            'std': epistemic_uncertainty,
            'entropy': entropy,
            'mean': mean_prob
        }
        
        return mean_prob, uncertainty_dict
    
    def _freeze_batchnorm(self):
        """Freeze BatchNorm layers to eval mode while keeping dropout active"""
        for module in self.model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                module.eval()
    
    def predict_with_confidence(
        self, 
        x: torch.Tensor, 
        confidence_threshold: float = 0.5
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict with confidence thresholding
        
        Args:
            x: Input tensor (B, C, H, W)
            confidence_threshold: Threshold for binary classification
            
        Returns:
            predictions: Binary predictions (B,)
            probabilities: Predicted probabilities (B,)
            uncertainties: Total uncertainty scores (B,)
        """
        mean_prob, uncertainty_dict = self.predict(x)
        
        predictions = (mean_prob >= confidence_threshold).long()
        uncertainties = uncertainty_dict['total']
        
        return predictions, mean_prob, uncertainties
    
    def get_uncertainty_quantiles(
        self, 
        x: torch.Tensor,
        quantiles: list = [0.025, 0.975]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get prediction intervals from MC samples
        
        Args:
            x: Input tensor (B, C, H, W)
            quantiles: List of quantile values
            
        Returns:
            lower_bound: Lower quantile (B,)
            upper_bound: Upper quantile (B,)
        """
        self.model.train()  # Enable dropout
        
        predictions = []
        for _ in range(self.n_samples):
            if hasattr(self.model, 'forward') and len(self.model.forward.__code__.co_varnames) > 3:
                logits, _, _ = self.model(x)
            else:
                logits = self.model(x)
            probs = torch.sigmoid(logits)
            predictions.append(probs)
        
        predictions = torch.stack(predictions, dim=0).squeeze(-1)  # (n_samples, B)
        
        lower_bound = torch.quantile(predictions, quantiles[0], dim=0)
        upper_bound = torch.quantile(predictions, quantiles[1], dim=0)
        
        return lower_bound, upper_bound


class EnsembleInference:
    """
    Ensemble inference for uncertainty estimation
    
    Uses multiple independently trained models for predictions.
    More robust than MC Dropout but requires multiple models.
    
    Args:
        models: List of trained models
        device: Torch device
    """
    
    def __init__(self, models: list, device: str = 'cpu'):
        self.models = models
        self.device = device
        for model in self.models:
            model.eval()
            model.to(device)
    
    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Ensemble prediction with uncertainty
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            mean_prob: Mean predicted probability
            uncertainty_dict: Uncertainty metrics
        """
        predictions = []
        
        for model in self.models:
            if hasattr(model, 'forward') and 'logvar' in str(model.forward.__code__.co_varnames):
                logits, _, _ = model(x)
            else:
                logits = model(x)
            probs = torch.sigmoid(logits)
            predictions.append(probs)
        
        predictions = torch.stack(predictions, dim=0)
        
        mean_prob = predictions.mean(dim=0).squeeze(1)
        std = predictions.std(dim=0).squeeze(1)
        
        uncertainty_dict = {
            'epistemic': std,
            'total': std,
            'std': std,
            'mean': mean_prob
        }
        
        return mean_prob, uncertainty_dict
