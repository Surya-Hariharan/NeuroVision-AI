"""
Evaluation script for brain tumor classification

Evaluates trained models on test set with comprehensive metrics:
    - Classification metrics (accuracy, precision, recall, F1, AUC)
    - Confidence calibration (ECE)
    - Confusion matrix
    - Per-class performance

Usage:
    python -m src.training.evaluate --checkpoint path/to/model.pth --config configs/baseline.yaml
"""

import os
import sys
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.config import load_config
from src.data import create_test_dataloader, get_test_transforms
from src.data.dataset import create_eval_dataloader_with_patient_ids
from src.models import BaselineResNet34, TumorNet34Bayes
from src.models.factory import create_model, load_checkpoint, is_bayesian_model
from src.evaluation.metrics import (
    compute_metrics, compute_calibration_metrics,
    aggregate_patient_predictions, compute_patient_level_metrics,
    plot_confusion_matrix
)
from src.utils.seed import set_seed
from src.utils.logger import setup_logger


def evaluate_model(
    model: nn.Module,
    test_loader,
    device: str,
    is_bayesian: bool = False,
    return_patient_ids: bool = False
) -> dict:
    """
    Evaluate model on test set
    
    Args:
        model: PyTorch model
        test_loader: Test data loader
        device: Device to run evaluation on
        is_bayesian: Whether model outputs Bayesian predictions
        return_patient_ids: Whether loader returns patient IDs
        
    Returns:
        Dictionary with predictions, labels, probabilities, and optionally patient_ids
    """
    model.eval()
    
    all_logits = []
    all_labels = []
    all_patient_ids = [] if return_patient_ids else None
    all_logvars = [] if is_bayesian else None
    
    print("\nRunning inference on test set...")
    
    with torch.no_grad():
        for batch_data in tqdm(test_loader, desc="Evaluating"):
            if return_patient_ids:
                images, labels, patient_ids = batch_data
                all_patient_ids.extend(patient_ids)
            else:
                images, labels = batch_data
            
            images = images.to(device)
            labels = labels.to(device)
            
            if is_bayesian:
                # Bayesian model returns (logits, logvar, kl)
                logits, logvar, _ = model(images)
                all_logvars.append(logvar.cpu())
            else:
                # Baseline model returns logits only
                logits = model(images)
            
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
    
    # Concatenate all batches
    logits = torch.cat(all_logits, dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy().squeeze()
    
    # Convert logits to probabilities
    probs = 1 / (1 + np.exp(-logits)).squeeze()  # Sigmoid
    
    # Prepare results
    results = {
        'logits': logits,
        'probs': probs,
        'labels': labels,
        'predictions': (probs >= 0.5).astype(int)
    }
    
    if return_patient_ids:
        results['patient_ids'] = all_patient_ids
    
    if is_bayesian:
        logvars = torch.cat(all_logvars, dim=0).numpy()
        results['logvars'] = logvars
        results['aleatoric_uncertainty'] = np.exp(logvars).squeeze()
    
    return results


def main(args):
    """
    Main evaluation function
    
    Args:
        args: Command line arguments
    """
    # Load configuration
    print(f"Loading config from: {args.config}")
    config = load_config(args.config)
    print(f"Model: {config.model_name}")
    
    # Set random seed
    set_seed(config.seed)
    
    # Setup logger
    logger = setup_logger(
        name=f"{config.experiment_name}_eval",
        log_dir=config.logs_dir,
        log_file=f"{config.experiment_name}_eval.log"
    )
    
    # Device setup
    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load test data
    img_size = config.get('data.img_size', 224)
    test_transform = get_test_transforms(img_size=img_size)
    
    data_root = Path(config.data_root)
    
    # Determine test data path
    if args.test_data is not None:
        test_data_path = Path(args.test_data)
        test_labels_path = Path(args.test_labels)
    else:
        # Try to find test data in data_root
        test_data_path = data_root / 'X_test.npy'
        test_labels_path = data_root / 'y_test.npy'
        
        if not test_data_path.exists():
            # Fall back to validation set
            logger.warning("Test set not found, using validation set")
            test_data_path = data_root / config['data']['val_data']
            test_labels_path = data_root / config['data']['val_labels']
    
    logger.info(f"Test data: {test_data_path}")
    
    # Determine metadata path
    metadata_path = data_root / 'metadata.csv'
    if not metadata_path.exists():
        logger.warning(f"Metadata not found at {metadata_path}, patient IDs will be inferred")
        metadata_path = None
    
    # Create test dataloader WITH patient IDs
    test_loader = create_eval_dataloader_with_patient_ids(
        data_path=str(test_data_path),
        labels_path=str(test_labels_path),
        metadata_path=str(metadata_path) if metadata_path else None,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        transform=test_transform,
        pin_memory=(device.type == 'cuda')
    )
    
    # Load model
    logger.info(f"Loading model from: {args.checkpoint}")
    
    # Create model
    model = create_model(
        model_name=config.model_name,
        num_classes=config['model']['num_classes'],
        dropout_p=config['model']['dropout_p'],
        pretrained=False,  # Loading trained weights
        in_channels=3
    )
    
    # Load checkpoint
    checkpoint_info = load_checkpoint(model, args.checkpoint, device)
    logger.info(f"Loaded checkpoint from epoch {checkpoint_info['epoch']}")
    
    model = model.to(device)
    model.eval()
    
    # Check if Bayesian model
    is_bayesian_flag = is_bayesian_model(config.model_name)
    
    # Run evaluation WITH patient IDs
    results = evaluate_model(
        model, test_loader, device, is_bayesian_flag, return_patient_ids=True
    )
    
    # ================================================================
    # SLICE-LEVEL METRICS (original evaluation)
    # ================================================================
    logger.info("\nComputing slice-level metrics...")
    slice_metrics = compute_metrics(
        labels=results['labels'],
        probs=results['probs'],
        threshold=0.5
    )
    
    # Compute calibration metrics
    calibration = compute_calibration_metrics(
        labels=results['labels'],
        probs=results['probs'],
        n_bins=15
    )
    
    # ================================================================
    # PATIENT-LEVEL METRICS (new evaluation)
    # ================================================================
    logger.info("\nComputing patient-level metrics...")
    
    # Aggregate to patient level
    patient_probs, patient_labels, unique_patients = aggregate_patient_predictions(
        probs=results['probs'],
        labels=results['labels'],
        patient_ids=results['patient_ids']
    )
    
    logger.info(f"Aggregated {len(results['labels'])} slices to {len(unique_patients)} patients")
    
    # Compute patient-level metrics
    patient_metrics = compute_patient_level_metrics(
        patient_probs=patient_probs,
        patient_labels=patient_labels,
        threshold=0.5
    )
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Test Samples: {len(results['labels'])}")
    print(f"\nClassification Metrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f}")
    print(f"  AUC-ROC:   {metrics['auc']:.4f}")
    print(f"\nCalibration Metrics:")
    print(f"  ECE: {calibration['ece']:.4f}")
    print(f"  MCE: {calibration['mce']:.4f}")
    
    if is_bayesian:
        mean_uncertainty = results['aleatoric_uncertainty'].mean()
        print(f"\n" + "-"*70)
        print(f"UNCERTAINTY METRICS")
        print("-"*70)
        print(f"  Mean Aleatoric Uncertainty: {mean_uncertainty:.4f}")
    
    print("="*70)
    
    # ================================================================
    # SAVE RESULTS
    # ================================================================
    output_dir = Path(args.output) if args.output else config.logs_dir / 'evaluation'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics as JSON
    metrics_file = output_dir / 'test_metrics.json'
    with open(metrics_file, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    logger.info(f"\nMetrics saved to: {metrics_file}")
    
    # Save predictions
    predictions_file = output_dir / 'test_predictions.npz'
    np.savez(
        predictions_file,
        # Slice-level
        slice_labels=results['labels'],
        slice_probs=results['probs'],
        slice_predictions=results['predictions'],
        slice_logits=results['logits'],
        patient_ids=results['patient_ids'],
        # Patient-level
        patient_labels=patient_labels,
        patient_probs=patient_probs,
        patient_predictions=(patient_probs >= 0.5).astype(int),
        unique_patients=unique_patients
    )
    logger.info(f"Predictions saved to: {predictions_file}")
    
    # ================================================================
    # PLOT CONFUSION MATRICES
    # ================================================================
    logger.info("\nGenerating confusion matrices...")
    
    # Slice-level confusion matrix
    plot_confusion_matrix(
        labels=results['labels'],
        predictions=results['predictions'],
        save_path=output_dir / 'slice_confusion_matrix.png',
        title='Slice-Level Confusion Matrix'
    )
    
    # Patient-level confusion matrix  
    patient_predictions = (patient_probs >= 0.5).astype(int)
    plot_confusion_matrix(
        labels=patient_labels,
        predictions=patient_predictions,
        save_path=output_dir / 'patient_confusion_matrix.png',
        title='Patient-Level Confusion Matrix'
    )
    
    logger.info("Evaluation complete!")
    
    return all_metrics


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Evaluate brain tumor classification model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint (.pth file)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to YAML configuration file'
    )
    
    parser.add_argument(
        '--test-data',
        type=str,
        default=None,
        help='Path to test data .npy file (optional)'
    )
    
    parser.add_argument(
        '--test-labels',
        type=str,
        default=None,
        help='Path to test labels .npy file (optional)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output directory for results (optional)'
    )
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    metrics = main(args)
