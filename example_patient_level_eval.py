"""
Example: Patient-Level Evaluation Output

This demonstrates the output format when running evaluation with patient-level metrics.

Run:
    python -m src.training.evaluate --checkpoint model.pt --config configs/baseline.yaml
"""

# ==============================================================================
# EXPECTED OUTPUT FORMAT
# ==============================================================================

"""
======================================================================
EVALUATION RESULTS
======================================================================
Total Samples: 42450 slices | 283 patients

----------------------------------------------------------------------
SLICE-LEVEL METRICS
----------------------------------------------------------------------
  Accuracy:  0.8534
  Precision: 0.8246
  Recall:    0.7891
  F1 Score:  0.8065
  AUC-ROC:   0.9123

  Calibration:
    ECE: 0.0421
    MCE: 0.0856

----------------------------------------------------------------------
PATIENT-LEVEL METRICS
----------------------------------------------------------------------
  Accuracy:    0.8940
  Precision:   0.8571
  Recall:      0.8400
  F1 Score:    0.8485
  AUC-ROC:     0.9345
  Sensitivity: 0.8400
  Specificity: 0.9286

  Confusion Matrix:
    TP: 84  FN: 16
    FP: 14  TN: 169

======================================================================

Metrics saved to: artifacts/logs/evaluation/test_metrics.json
Predictions saved to: artifacts/logs/evaluation/test_predictions.npz

Generating confusion matrices...
Confusion matrix saved to: artifacts/logs/evaluation/slice_confusion_matrix.png
Confusion matrix saved to: artifacts/logs/evaluation/patient_confusion_matrix.png

Evaluation complete!
"""

# ==============================================================================
# SAVED FILES
# ==============================================================================

"""
1. test_metrics.json
   - Contains all slice-level and patient-level metrics in JSON format
   - Can be loaded for analysis

2. test_predictions.npz
   - Contains:
     * slice_labels, slice_probs, slice_predictions, slice_logits
     * patient_ids (mapping slices to patients)
     * patient_labels, patient_probs, patient_predictions
     * unique_patients (list of patient IDs)

3. slice_confusion_matrix.png
   - Confusion matrix visualization for slice-level predictions

4. patient_confusion_matrix.png
   - Confusion matrix visualization for patient-level predictions
"""

# ==============================================================================
# KEY DIFFERENCES: SLICE vs PATIENT LEVEL
# ==============================================================================

"""
SLICE-LEVEL:
- Evaluates each 2D slice independently
- Total: ~42,000 slices
- More granular but may overweight patients with many slices
- Lower metrics typically (harder problem)

PATIENT-LEVEL:
- Aggregates slices per patient using MAX probability
  (if ANY slice shows tumor, patient is positive)
- Total: ~280 patients
- Clinically more relevant
- Higher metrics typically (easier problem with aggregation)

CLINICAL RELEVANCE:
- Patient-level is what matters for diagnosis
- A patient has tumor if ANY slice shows tumor tissue (TAR >= 1%)
- MAX aggregation makes clinical sense for this problem
"""

# ==============================================================================
# LOADING AND ANALYZING RESULTS
# ==============================================================================

import numpy as np
import json

# Load metrics
with open('artifacts/logs/evaluation/test_metrics.json', 'r') as f:
    metrics = json.load(f)

print(f"Slice-level AUC: {metrics['roc_auc']:.4f}")
print(f"Patient-level AUC: {metrics['patient_auc']:.4f}")

# Load predictions
data = np.load('artifacts/logs/evaluation/test_predictions.npz', allow_pickle=True)

# Slice-level
slice_labels = data['slice_labels']
slice_probs = data['slice_probs']
patient_ids = data['patient_ids']

# Patient-level
patient_labels = data['patient_labels']
patient_probs = data['patient_probs']
unique_patients = data['unique_patients']

print(f"\nTotal slices: {len(slice_labels)}")
print(f"Total patients: {len(unique_patients)}")

# ==============================================================================
# BACKWARD COMPATIBILITY VERIFIED
# ==============================================================================

"""
The following features are PRESERVED:
✓ Slice-level metrics unchanged (same computation)
✓ Old metric names still present in JSON
✓ Existing scripts that use slice-level metrics work unchanged
✓ New patient-level metrics are ADDITIVE only

CHANGES:
✓ Dataset now collects patient IDs during evaluation
✓ Patient-level metrics are computed alongside slice-level
✓ Two confusion matrices generated instead of one
✓ Enhanced console output with both metric types
"""
