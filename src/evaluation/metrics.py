"""
Evaluation Metrics for Brain Tumor Classification

Includes standard classification metrics and calibration metrics
for uncertainty evaluation.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, average_precision_score
)
from typing import Dict, Tuple


def compute_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Compute comprehensive classification metrics
    
    Args:
        labels: Ground truth labels (N,)
        probs: Predicted probabilities (N,)
        threshold: Decision threshold for binary classification
        
    Returns:
        Dictionary with metrics: acc, prec, rec, f1, auc, ap
    """
    # Binary predictions
    preds = (probs >= threshold).astype(np.int32)
    
    # Check if labels are binary
    if len(np.unique(labels)) < 2:
        print("Warning: Only one class present in labels")
        auc = 0.5
        ap = 0.5
    else:
        auc = roc_auc_score(labels, probs)
        ap = average_precision_score(labels, probs)
    
    metrics = {
        'accuracy': float(accuracy_score(labels, preds)),
        'precision': float(precision_score(labels, preds, zero_division=0)),
        'recall': float(recall_score(labels, preds, zero_division=0)),
        'f1_score': float(f1_score(labels, preds, zero_division=0)),
        'roc_auc': float(auc),
        'avg_precision': float(ap),
        'threshold': float(threshold)
    }
    
    # Add confusion matrix components
    if len(np.unique(labels)) >= 2:
        tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
        metrics.update({
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp),
            'specificity': float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
            'sensitivity': float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        })
    
    return metrics


def compute_calibration(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Expected Calibration Error (ECE)
    
    ECE measures the difference between predicted confidence and actual accuracy.
    A well-calibrated model has low ECE.
    
    Args:
        probs: Predicted probabilities (N,)
        labels: Ground truth labels (N,)
        n_bins: Number of bins for calibration
        
    Returns:
        ece: Expected Calibration Error
        bin_accuracies: Accuracy in each bin
        bin_confidences: Mean confidence in each bin
        bin_counts: Number of samples in each bin
    """
    # Create bins
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(probs, bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    
    ece = 0.0
    bin_accuracies = np.zeros(n_bins)
    bin_confidences = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins)
    
    for b in range(n_bins):
        mask = bin_indices == b
        if mask.sum() == 0:
            continue
        
        bin_probs = probs[mask]
        bin_labels = labels[mask]
        bin_preds = (bin_probs >= 0.5).astype(int)
        
        # Confidence and accuracy in this bin
        confidence = bin_probs.mean()
        accuracy = (bin_preds == bin_labels).mean()
        
        # Weighted contribution to ECE
        weight = mask.sum() / len(probs)
        ece += weight * abs(accuracy - confidence)
        
        bin_accuracies[b] = accuracy
        bin_confidences[b] = confidence
        bin_counts[b] = mask.sum()
    
    return float(ece), bin_accuracies, bin_confidences, bin_counts


def compute_calibration_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15
) -> Dict[str, float]:
    """
    Compute calibration metrics as a dictionary
    
    Convenience wrapper around compute_calibration() that returns
    metrics in dictionary format for easy logging.
    
    Args:
        labels: Ground truth labels (N,)
        probs: Predicted probabilities (N,)
        n_bins: Number of bins for calibration
        
    Returns:
        Dictionary with 'ece' and 'mce' (Maximum Calibration Error)
    """
    ece, bin_accuracies, bin_confidences, bin_counts = compute_calibration(
        probs, labels, n_bins
    )
    
    # Compute Maximum Calibration Error (MCE)
    # MCE is the worst-case calibration error across all bins
    valid_bins = bin_counts > 0
    if valid_bins.sum() > 0:
        bin_errors = np.abs(bin_accuracies[valid_bins] - bin_confidences[valid_bins])
        mce = float(bin_errors.max())
    else:
        mce = 0.0
    
    return {
        'ece': float(ece),
        'mce': float(mce)
    }


def compute_optimal_threshold(
    labels: np.ndarray,
    probs: np.ndarray,
    metric: str = 'f1'
) -> Tuple[float, float]:
    """
    Find optimal classification threshold
    
    Args:
        labels: Ground truth labels (N,)
        probs: Predicted probabilities (N,)
        metric: Metric to optimize ('f1', 'balanced_accuracy', 'youden')
        
    Returns:
        optimal_threshold: Best threshold value
        metric_value: Value of metric at optimal threshold
    """
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(labels, probs)
    
    if metric == 'f1':
        # Maximize F1 score
        f1_scores = []
        for threshold in thresholds:
            preds = (probs >= threshold).astype(int)
            f1 = f1_score(labels, preds, zero_division=0)
            f1_scores.append(f1)
        best_idx = np.argmax(f1_scores)
        return float(thresholds[best_idx]), float(f1_scores[best_idx])
    
    elif metric == 'balanced_accuracy':
        # Maximize balanced accuracy = (TPR + TNR) / 2
        balanced_acc = (tpr + (1 - fpr)) / 2
        best_idx = np.argmax(balanced_acc)
        return float(thresholds[best_idx]), float(balanced_acc[best_idx])
    
    elif metric == 'youden':
        # Maximize Youden's J statistic = TPR - FPR
        j_scores = tpr - fpr
        best_idx = np.argmax(j_scores)
        return float(thresholds[best_idx]), float(j_scores[best_idx])
    
    else:
        raise ValueError(f"Unknown metric: {metric}")


class EarlyStoppingAUC:
    """
    Early stopping based on validation AUC
    
    Stops training when validation AUC stops improving.
    
    Args:
        patience: Number of epochs to wait before stopping
        min_delta: Minimum improvement to count as progress
        mode: 'max' for maximizing metric (default), 'min' for minimizing
    """
    
    def __init__(self, patience: int = 5, min_delta: float = 1e-4, mode: str = 'max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = -np.inf if mode == 'max' else np.inf
        self.should_stop = False
        self.best_epoch = 0
    
    def step(self, metric_value: float, epoch: int = 0):
        """
        Update early stopping state
        
        Args:
            metric_value: Current metric value
            epoch: Current epoch number
        """
        if self.mode == 'max':
            improved = metric_value > self.best_value + self.min_delta
        else:
            improved = metric_value < self.best_value - self.min_delta
        
        if improved:
            self.best_value = metric_value
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
    
    def reset(self):
        """Reset early stopping state"""
        self.counter = 0
        self.best_value = -np.inf if self.mode == 'max' else np.inf
        self.should_stop = False
        self.best_epoch = 0


def print_metrics(metrics: Dict[str, float], prefix: str = ""):
    """
    Pretty print metrics
    
    Args:
        metrics: Dictionary of metrics
        prefix: Prefix for print (e.g., 'Train', 'Val')
    """
    print(f"\n{prefix} Metrics:")
    print("-" * 50)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key:20s}: {value:.4f}")
        else:
            print(f"  {key:20s}: {value}")
    print("-" * 50)
