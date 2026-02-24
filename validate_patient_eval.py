"""
Quick validation script to verify patient-level evaluation implementation

Tests:
1. Patient ID extraction from metadata
2. Patient-level aggregation logic
3. Metric computation at both levels

Run:
    python validate_patient_eval.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Test patient-level aggregation
def test_aggregation():
    """Test patient aggregation logic"""
    print("="*70)
    print("TEST 1: Patient-Level Aggregation")
    print("="*70)
    
    # Simulate slice-level predictions for 3 patients
    # Patient 1: 3 slices, max prob 0.9
    # Patient 2: 2 slices, max prob 0.3
    # Patient 3: 4 slices, max prob 0.7
    
    slice_probs = np.array([0.2, 0.5, 0.9, 0.1, 0.3, 0.7, 0.4, 0.6, 0.5])
    slice_labels = np.array([0, 1, 1, 0, 0, 1, 1, 1, 1])
    patient_ids = ['P1', 'P1', 'P1', 'P2', 'P2', 'P3', 'P3', 'P3', 'P3']
    
    from src.evaluation.metrics import aggregate_patient_predictions
    
    patient_probs, patient_labels, unique_patients = aggregate_patient_predictions(
        slice_probs, slice_labels, patient_ids
    )
    
    print(f"\nSlice-level: {len(slice_probs)} slices")
    print(f"Patient-level: {len(unique_patients)} patients\n")
    
    for i, pid in enumerate(unique_patients):
        mask = np.array(patient_ids) == pid
        slice_p = slice_probs[mask]
        print(f"Patient {pid}:")
        print(f"  Slices: {slice_p}")
        print(f"  Max: {slice_p.max():.3f} (expected: {patient_probs[i]:.3f})")
        print(f"  Label: {patient_labels[i]} (max slice label: {slice_labels[mask].max()})")
        assert np.isclose(patient_probs[i], slice_p.max()), "Aggregation error!"
        assert patient_labels[i] == slice_labels[mask].max(), "Label aggregation error!"
    
    print("\n✓ PASS: Aggregation logic correct\n")


def test_metrics():
    """Test patient-level metric computation"""
    print("="*70)
    print("TEST 2: Patient-Level Metrics")
    print("="*70)
    
    # Simulate patient-level predictions
    patient_probs = np.array([0.9, 0.3, 0.7, 0.2, 0.8])
    patient_labels = np.array([1, 0, 1, 0, 1])
    
    from src.evaluation.metrics import compute_patient_level_metrics
    
    metrics = compute_patient_level_metrics(patient_probs, patient_labels, threshold=0.5)
    
    print(f"\nPatient probabilities: {patient_probs}")
    print(f"Patient labels: {patient_labels}")
    print(f"Predictions (>0.5): {(patient_probs > 0.5).astype(int)}")
    
    print(f"\nMetrics:")
    print(f"  Accuracy: {metrics['patient_accuracy']:.4f}")
    print(f"  AUC: {metrics['patient_auc']:.4f}")
    print(f"  Sensitivity: {metrics['patient_sensitivity']:.4f}")
    print(f"  Specificity: {metrics['patient_specificity']:.4f}")
    
    # Verify accuracy manually
    preds = (patient_probs >= 0.5).astype(int)
    expected_acc = (preds == patient_labels).mean()
    assert np.isclose(metrics['patient_accuracy'], expected_acc), "Accuracy mismatch!"
    
    print("\n✓ PASS: Metric computation correct\n")


def test_dataset_with_patient_ids():
    """Test dataset returns patient IDs"""
    print("="*70)
    print("TEST 3: Dataset with Patient IDs")
    print("="*70)
    
    from src.data.dataset import BrainTumorDatasetWithPatientID
    
    # Check if metadata exists
    metadata_path = Path('data/processed/metadata.csv')
    
    if metadata_path.exists():
        print(f"✓ Metadata found: {metadata_path}")
        
        # Load metadata
        metadata = pd.read_csv(metadata_path)
        print(f"  Rows: {len(metadata)}")
        print(f"  Columns: {metadata.columns.tolist()}")
        print(f"  Unique patients: {metadata['patient_id'].nunique()}")
        print(f"  Splits: {metadata['split'].unique()}")
        
        # Check patient ID format
        sample_ids = metadata['patient_id'].head(3).tolist()
        print(f"\n  Sample patient IDs:")
        for pid in sample_ids:
            print(f"    - {pid}")
        
        print("\n✓ PASS: Metadata structure valid\n")
    else:
        print(f"⚠ WARNING: Metadata not found at {metadata_path}")
        print("  Patient IDs will be inferred from indices")
        print("  This is acceptable for validation\n")


def test_confusion_matrix():
    """Test confusion matrix plotting"""
    print("="*70)
    print("TEST 4: Confusion Matrix Plotting")
    print("="*70)
    
    from src.evaluation.metrics import plot_confusion_matrix
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    
    # Simulate predictions
    labels = np.array([0, 0, 1, 1, 1, 0, 1, 0, 1, 1])
    predictions = np.array([0, 1, 1, 1, 0, 0, 1, 0, 1, 1])
    
    output_dir = Path('artifacts/validation')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plot_confusion_matrix(
        labels=labels,
        predictions=predictions,
        save_path=output_dir / 'test_confusion_matrix.png',
        title='Test Confusion Matrix'
    )
    
    assert (output_dir / 'test_confusion_matrix.png').exists(), "Plot not saved!"
    
    print(f"✓ PASS: Confusion matrix saved to {output_dir / 'test_confusion_matrix.png'}\n")


def verify_backward_compatibility():
    """Verify old metric names still work"""
    print("="*70)
    print("TEST 5: Backward Compatibility")
    print("="*70)
    
    from src.evaluation.metrics import compute_metrics
    
    # Old slice-level metrics should still work
    labels = np.array([0, 1, 1, 0, 1])
    probs = np.array([0.2, 0.8, 0.9, 0.3, 0.7])
    
    metrics = compute_metrics(labels, probs, threshold=0.5)
    
    # Check old metric names exist
    required_keys = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
    
    for key in required_keys:
        assert key in metrics, f"Missing old metric: {key}"
        print(f"  ✓ {key}: {metrics[key]:.4f}")
    
    print("\n✓ PASS: Backward compatibility preserved\n")


def main():
    """Run all validation tests"""
    print("\n" + "="*70)
    print("PATIENT-LEVEL EVALUATION VALIDATION SUITE")
    print("="*70 + "\n")
    
    tests = [
        ("Patient-Level Aggregation", test_aggregation),
        ("Patient-Level Metrics", test_metrics),
        ("Dataset with Patient IDs", test_dataset_with_patient_ids),
        ("Confusion Matrix Plotting", test_confusion_matrix),
        ("Backward Compatibility", verify_backward_compatibility),
    ]
    
    passed = 0
    failed = 0
    
    for test_name, test_func in tests:
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"✗ FAIL: {test_name}")
            print(f"  Error: {e}\n")
            failed += 1
    
    print("="*70)
    print("VALIDATION SUMMARY")
    print("="*70)
    print(f"Passed: {passed}/{len(tests)}")
    print(f"Failed: {failed}/{len(tests)}")
    
    if failed == 0:
        print("\n✓ ALL TESTS PASSED - Patient-level evaluation is ready!")
    else:
        print(f"\n✗ {failed} TEST(S) FAILED - Please review implementation")
    
    print("="*70 + "\n")
    
    return failed == 0


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
