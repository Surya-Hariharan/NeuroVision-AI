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
        Perform MC Dropout inference
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            mean_prob: Mean predicted probability (B,)
            uncertainty_dict: Dictionary containing:
                - epistemic: Variance across predictions
                - aleatoric: Mean predicted variance
                - total: Combined uncertainty
                - std: Standard deviation of predictions
        """
        self.model.train()  # Enable dropout
        
        predictions = []
        aleatoric_vars = []
        
        # Perform multiple forward passes
        for _ in range(self.n_samples):
            if hasattr(self.model, 'forward') and 'logvar' in str(self.model.forward.__code__.co_varnames):
                # Bayesian model with aleatoric uncertainty
                logits, logvar, _ = self.model(x)
                probs = torch.sigmoid(logits)
                predictions.append(probs)
                aleatoric_vars.append(torch.exp(logvar))
            else:
                # Standard model
                logits = self.model(x)
                probs = torch.sigmoid(logits)
                predictions.append(probs)
        
        # Stack predictions
        predictions = torch.stack(predictions, dim=0)  # (n_samples, B, 1)
        
        # Compute mean and epistemic uncertainty
        mean_prob = predictions.mean(dim=0).squeeze(1)  # (B,)
        epistemic_uncertainty = predictions.std(dim=0).squeeze(1)  # (B,)
        
        # Compute aleatoric uncertainty if available
        if aleatoric_vars:
            aleatoric_vars = torch.stack(aleatoric_vars, dim=0)  # (n_samples, B, 1)
            aleatoric_uncertainty = aleatoric_vars.mean(dim=0).sqrt().squeeze(1)  # (B,)
        else:
            aleatoric_uncertainty = torch.zeros_like(mean_prob)
        
        # Total uncertainty (via law of total variance)
        total_uncertainty = torch.sqrt(
            epistemic_uncertainty ** 2 + aleatoric_uncertainty ** 2 + 1e-8
        )
        
        uncertainty_dict = {
            'epistemic': epistemic_uncertainty,
            'aleatoric': aleatoric_uncertainty,
            'total': total_uncertainty,
            'std': epistemic_uncertainty,
            'mean': mean_prob
        }
        
        return mean_prob, uncertainty_dict
    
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
