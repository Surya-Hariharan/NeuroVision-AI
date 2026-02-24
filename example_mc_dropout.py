"""
Example usage of MC Dropout uncertainty estimation

Demonstrates both deterministic and MC Dropout inference modes.

Usage:
    python example_mc_dropout.py --checkpoint path/to/model.pt --image path/to/mri.npy
"""

import os
import sys
import argparse
from pathlib import Path

# Configure MC Dropout before importing
os.environ['MC_DROPOUT_SAMPLES'] = '20'
os.environ['UNCERTAINTY_THRESHOLD'] = '0.45'

from src.app.inference import BrainTumorInference


def main():
    parser = argparse.ArgumentParser(description='MC Dropout Inference Example')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--image', type=str, required=True, help='Path to MRI image (.npy file)')
    parser.add_argument('--model-name', type=str, default='BaselineResNet34', help='Model architecture')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda/cpu)')
    args = parser.parse_args()
    
    # Initialize inference engine
    print("Initializing inference engine...")
    inference = BrainTumorInference(
        model_path=args.checkpoint,
        model_name=args.model_name,
        device=args.device
    )
    
    print("\n" + "="*70)
    print("EXAMPLE 1: Deterministic Inference (Fast, No Uncertainty)")
    print("="*70)
    
    # Deterministic prediction (dropout disabled)
    prob = inference.predict(
        image=args.image,
        use_mc_dropout=False,
        return_probability=True
    )
    
    prediction = "Tumor" if prob > 0.5 else "No Tumor"
    confidence = prob if prob > 0.5 else 1 - prob
    
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Probability: {prob:.4f}")
    
    print("\n" + "="*70)
    print("EXAMPLE 2: MC Dropout Inference (With Uncertainty Estimation)")
    print("="*70)
    
    # MC Dropout prediction with full uncertainty information
    result = inference.predict(
        image=args.image,
        use_mc_dropout=True,
        return_uncertainty=True
    )
    
    print(f"Prediction: {result['prediction']}")
    print(f"Probability: {result['probability']:.4f}")
    print(f"Entropy: {result['entropy']:.4f} (max: 0.693)")
    print(f"Variance: {result['variance']:.6f}")
    print(f"Std: {result['std']:.4f}")
    print(f"Rejected: {result['rejected']}")
    print(f"MC Samples: {result['mc_samples']}")
    print(f"Threshold: {result['uncertainty_threshold']:.4f}")
    print(f"Latency: {result['latency_ms']:.1f} ms")
    
    # Interpretation
    print("\n" + "="*70)
    print("INTERPRETATION")
    print("="*70)
    
    if result['rejected']:
        print("⚠ HIGH UNCERTAINTY - Human review recommended")
        print(f"  Entropy ({result['entropy']:.4f}) exceeds threshold ({result['uncertainty_threshold']:.4f})")
        print("  Model is uncertain about this prediction")
    elif result['entropy'] < 0.3:
        print("✓ LOW UNCERTAINTY - High confidence prediction")
        print(f"  Entropy ({result['entropy']:.4f}) indicates strong agreement across MC samples")
        print(f"  Safe for automated decision")
    else:
        print("~ MODERATE UNCERTAINTY - Consider context")
        print(f"  Entropy ({result['entropy']:.4f}) shows some model disagreement")
        print("  May benefit from human review for critical cases")
    
    print("\n" + "="*70)
    print("EXAMPLE 3: Batch Processing with MC Dropout")
    print("="*70)
    
    # Process multiple images
    images = [args.image] * 3  # Example with same image repeated
    
    print(f"Processing {len(images)} images with MC Dropout...")
    
    for i, image_path in enumerate(images, 1):
        result = inference.predict(
            image=image_path,
            use_mc_dropout=True,
            return_uncertainty=True
        )
        
        print(f"\nImage {i}:")
        print(f"  Prediction: {result['prediction']:12s} | Prob: {result['probability']:.4f} | Entropy: {result['entropy']:.4f}")
    
    print("\n" + "="*70)
    print("EXAMPLE 4: Custom MC Parameters")
    print("="*70)
    
    # Modify MC parameters dynamically
    original_samples = inference.mc_dropout_samples
    original_threshold = inference.uncertainty_threshold
    
    print(f"Original config: samples={original_samples}, threshold={original_threshold:.4f}")
    
    # Increase samples for higher accuracy
    inference.mc_dropout_samples = 50
    inference.uncertainty_threshold = 0.40
    
    print(f"Updated config: samples={inference.mc_dropout_samples}, threshold={inference.uncertainty_threshold:.4f}")
    
    result_high_accuracy = inference.predict(
        image=args.image,
        use_mc_dropout=True,
        return_uncertainty=True
    )
    
    print(f"\nHigh-accuracy prediction:")
    print(f"  Prediction: {result_high_accuracy['prediction']}")
    print(f"  Entropy: {result_high_accuracy['entropy']:.4f}")
    print(f"  Latency: {result_high_accuracy['latency_ms']:.1f} ms")
    
    # Restore original settings
    inference.mc_dropout_samples = original_samples
    inference.uncertainty_threshold = original_threshold
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"✓ Deterministic mode: Fast ({prob:.4f} probability)")
    print(f"✓ MC Dropout mode: Uncertainty-aware (entropy={result['entropy']:.4f})")
    print(f"✓ High-accuracy mode: 50 samples (entropy={result_high_accuracy['entropy']:.4f})")
    print("\nMC Dropout provides reliable uncertainty estimation for medical AI!")


if __name__ == "__main__":
    main()
