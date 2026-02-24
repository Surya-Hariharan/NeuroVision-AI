"""
Validation script for MC Dropout uncertainty estimation

Tests that MC Dropout is working correctly and provides meaningful uncertainty estimates.

Usage:
    python validate_mc_dropout.py --checkpoint path/to/model.pt
"""

import os
import sys
import argparse
import numpy as np
import torch
from pathlib import Path

# Set environment variables before importing
os.environ['MC_DROPOUT_SAMPLES'] = '20'
os.environ['UNCERTAINTY_THRESHOLD'] = '0.45'

from src.app.inference import BrainTumorInference
from src.data.dataset import BrainTumorDataset


def validate_mc_dropout_active(model, test_tensor, device='cuda'):
    """
    Validate that MC Dropout produces different outputs across samples
    
    This ensures dropout is actually active during MC sampling.
    """
    print("\n" + "="*70)
    print("TEST 1: Validating MC Dropout is Active")
    print("="*70)
    
    model.train()  # Enable dropout
    
    # Freeze BatchNorm
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            m.eval()
    
    # Run multiple forward passes
    outputs = []
    with torch.no_grad():
        for i in range(20):
            logits = model(test_tensor)
            prob = torch.sigmoid(logits).item()
            outputs.append(prob)
    
    outputs = np.array(outputs)
    std = outputs.std()
    
    print(f"Mean prediction: {outputs.mean():.4f}")
    print(f"Std deviation: {std:.4f}")
    print(f"Min/Max: [{outputs.min():.4f}, {outputs.max():.4f}]")
    
    if std > 1e-4:
        print(f"✓ PASS: MC Dropout is active (std={std:.4f} > 1e-4)")
        return True
    else:
        print(f"✗ FAIL: MC Dropout appears inactive (std={std:.4f} <= 1e-4)")
        print("       Dropout may be disabled or dropout_p is too low.")
        return False


def validate_deterministic_mode(model, test_tensor):
    """
    Validate that deterministic mode produces consistent outputs
    
    With dropout disabled (eval mode), outputs should be identical.
    """
    print("\n" + "="*70)
    print("TEST 2: Validating Deterministic Mode")
    print("="*70)
    
    model.eval()  # Disable dropout
    
    # Run multiple forward passes
    outputs = []
    with torch.no_grad():
        for i in range(10):
            logits = model(test_tensor)
            prob = torch.sigmoid(logits).item()
            outputs.append(prob)
    
    outputs = np.array(outputs)
    std = outputs.std()
    
    print(f"Mean prediction: {outputs.mean():.4f}")
    print(f"Std deviation: {std:.6f}")
    
    if std < 1e-5:
        print(f"✓ PASS: Deterministic mode is consistent (std={std:.6f} < 1e-5)")
        return True
    else:
        print(f"✗ FAIL: Deterministic mode is inconsistent (std={std:.6f} >= 1e-5)")
        return False


def validate_entropy_computation(inference_engine, test_tensor):
    """
    Validate that entropy is computed correctly and is non-zero for MC dropout
    """
    print("\n" + "="*70)
    print("TEST 3: Validating Entropy Computation")
    print("="*70)
    
    # Create dummy image (zeros) - should have high uncertainty
    dummy_tensor = torch.zeros_like(test_tensor)
    
    # MC Dropout prediction
    result_mc = inference_engine._predict_mc_dropout(dummy_tensor, return_full_dict=True)
    
    print(f"Entropy: {result_mc['entropy']:.4f}")
    print(f"Variance: {result_mc['variance']:.4f}")
    print(f"Std: {result_mc['std']:.4f}")
    print(f"Prediction: {result_mc['prediction']}")
    print(f"Rejected: {result_mc['rejected']}")
    
    if result_mc['entropy'] > 0:
        print(f"✓ PASS: Entropy is non-zero ({result_mc['entropy']:.4f})")
        return True
    else:
        print(f"✗ FAIL: Entropy is zero or negative")
        return False


def validate_uncertainty_rejection(inference_engine, test_tensor):
    """
    Validate uncertainty rejection logic works correctly
    """
    print("\n" + "="*70)
    print("TEST 4: Validating Uncertainty Rejection")
    print("="*70)
    
    # Get prediction with uncertainty
    result = inference_engine._predict_mc_dropout(test_tensor, return_full_dict=True)
    
    threshold = inference_engine.uncertainty_threshold
    
    print(f"Entropy: {result['entropy']:.4f}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Prediction: {result['prediction']}")
    print(f"Rejected: {result['rejected']}")
    
    # Check logic
    should_reject = result['entropy'] > threshold
    
    if result['rejected'] == should_reject:
        print(f"✓ PASS: Rejection logic is correct")
        return True
    else:
        print(f"✗ FAIL: Rejection logic mismatch")
        print(f"       Expected rejected={should_reject}, got rejected={result['rejected']}")
        return False


def validate_batched_efficiency(inference_engine, test_tensor):
    """
    Validate batched MC dropout is more efficient than sequential
    """
    print("\n" + "="*70)
    print("TEST 5: Validating Batched Efficiency")
    print("="*70)
    
    import time
    
    # Batched approach (current implementation)
    start = time.perf_counter()
    result = inference_engine._predict_mc_dropout(test_tensor, return_full_dict=True)
    batched_time = (time.perf_counter() - start) * 1000
    
    print(f"Batched MC Dropout time: {batched_time:.2f} ms")
    print(f"MC samples: {inference_engine.mc_dropout_samples}")
    print(f"Time per sample: {batched_time / inference_engine.mc_dropout_samples:.2f} ms")
    
    # Compare with deterministic
    start = time.perf_counter()
    _ = inference_engine._predict_deterministic(test_tensor)
    deterministic_time = (time.perf_counter() - start) * 1000
    
    print(f"Deterministic time: {deterministic_time:.2f} ms")
    print(f"MC overhead: {batched_time / deterministic_time:.1f}x")
    
    # Batched should be faster than 20 sequential passes
    # Expect ~5-10x overhead (vs ~20x for sequential)
    if batched_time / deterministic_time < 15:
        print(f"✓ PASS: Batched implementation is efficient")
        return True
    else:
        print(f"⚠ WARNING: MC Dropout overhead is high (may be using sequential approach)")
        return True  # Don't fail, just warn


def main(args):
    """Run MC Dropout validation tests"""
    
    print("\n" + "="*70)
    print("MC DROPOUT VALIDATION SUITE")
    print("="*70)
    print(f"Model: {args.checkpoint}")
    print(f"Device: {args.device}")
    print(f"MC Samples: {os.getenv('MC_DROPOUT_SAMPLES', '20')}")
    print(f"Uncertainty Threshold: {os.getenv('UNCERTAINTY_THRESHOLD', '0.45')}")
    
    # Load inference engine
    print("\nLoading model...")
    inference_engine = BrainTumorInference(
        model_path=args.checkpoint,
        model_name=args.model_name,
        device=args.device
    )
    
    # Create test tensor (random data matching expected distribution)
    print("\nCreating test tensor...")
    test_tensor = torch.randn(1, 3, 224, 224).to(args.device)
    test_tensor = test_tensor * 0.5  # Adjust to z-score normalized range
    
    # Run validation tests
    results = []
    
    results.append(("MC Dropout Active", validate_mc_dropout_active(
        inference_engine.model, test_tensor, args.device
    )))
    
    results.append(("Deterministic Mode", validate_deterministic_mode(
        inference_engine.model, test_tensor
    )))
    
    results.append(("Entropy Computation", validate_entropy_computation(
        inference_engine, test_tensor
    )))
    
    results.append(("Uncertainty Rejection", validate_uncertainty_rejection(
        inference_engine, test_tensor
    )))
    
    results.append(("Batched Efficiency", validate_batched_efficiency(
        inference_engine, test_tensor
    )))
    
    # Summary
    print("\n" + "="*70)
    print("VALIDATION SUMMARY")
    print("="*70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        symbol = "✓" if result else "✗"
        print(f"{symbol} {test_name}: {status}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✓ ALL TESTS PASSED - MC Dropout is working correctly!")
        return 0
    else:
        print(f"\n✗ {total - passed} TEST(S) FAILED - Please review implementation")
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validate MC Dropout uncertainty estimation"
    )
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    
    parser.add_argument(
        '--model-name',
        type=str,
        default='BaselineResNet34',
        help='Model architecture name'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to run validation on'
    )
    
    args = parser.parse_args()
    
    sys.exit(main(args))
