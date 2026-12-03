# Dataset

All numbers on this page were computed from the local copy of the data with the code in `src/data` and
notebook 1.

## Source

The labeled training cases of **BraTS 2021 Task 1** ([Baid et al., 2021](https://arxiv.org/abs/2107.02314)):
preoperative MRI of glioma patients from several institutions. The challenge organizers had already
co-registered each patient's sequences to a common anatomical template, resampled them to 1 mm,
removed the skull, and provided expert-reviewed segmentations.

The data is not part of this repository. Download it under its own terms.

| Property | Value |
| --- | --- |
| Patients | 1,251 |
| Files | 6,255 NIfTI files (four sequences and one mask each) |
| Grid | 240 × 240 × 155 voxels, 1 × 1 × 1 mm, stored LPS, for every file |
| Image file types | Mostly `int16`; about 15% of patients are `float32` |
| Exact duplicate files within a sequence | None found |
| Brain volume (training patients) | 823 to 2,008 mL |

## Folder layout

```
data/raw/brats2021/BraTS2021_00000/
    BraTS2021_00000_flair.nii.gz
    BraTS2021_00000_t1.nii.gz
    BraTS2021_00000_t1ce.nii.gz
    BraTS2021_00000_t2.nii.gz
    BraTS2021_00000_seg.nii.gz
```

## Labels

| Value in the file | Tissue | Value inside the model |
| --- | --- | --- |
| 0 | Background | 0 |
| 1 | Necrotic or non-enhancing tumor core | 1 |
| 2 | Edema or invaded tissue | 2 |
| 4 | Enhancing tumor | 3 |

Masks are written back with the original value 4. The three scored regions are unions of these labels:
whole tumor (1, 2, 4), tumor core (1, 4) and enhancing tumor (4).

## Split

The split is by **patient** and fixed. All slices, planes and sequences of a patient stay in one part.

| Part | Patients | Used for |
| --- | --- | --- |
| Train | 875 | Learning the weights |
| Validation | 188 | Choosing the best epoch (a fixed subset of 64), then postprocessing and the warning level (all 188) |
| Test | 188 | One final score. Not used for any decision |

`python -m src.data.build_brats_index` writes the manifest to `artifacts/dataset_split/patients.csv`, with
each patient's partition, file paths, mask volumes, mask centroid and tumor-size quartile.

**This is not a site-held-out split.** Patients from the same institution appear in all three parts, so test
results will not show how the model behaves at a new hospital.

## Tumor burden

| | Value |
| --- | --- |
| Whole-tumor volume, median (range) | 89 mL (2.8 to 362 mL) |
| Median whole tumor: train / validation / test | 89.5 / 85.4 / 96.1 mL |
| Size quartile limits, from training patients | 45.3, 89.5 and 134.1 mL |
| Patients without enhancing tumor | 33 (26 train, 2 validation, 5 test) |
| Patients without tumor core | 6 |

Side of the tumor (more than 90% of it on one side): left 578, right 505, crossing the midline 168.

## Quality audit

Notebook 1 flags patients for review. **No patient is removed.**

| Flag | Patients | Rule |
| --- | --- | --- |
| Brain masks differ between sequences | 27 | More than 1% of brain voxels disagree with FLAIR |
| Weak enhancement on T1ce | 20 | Enhancing region brightens little from T1 to T1ce |
| Weak FLAIR contrast | 3 | Tumor barely differs from other brain on FLAIR |

The audit is saved as `artifacts/dataset_split/case_audit.csv`.

## How the scans were acquired

Every file shares one grid, but the original scans were not acquired the same way. A sequence acquired
with thick slices, or in another plane, stays blurred along its original slice direction after
resampling to 1 mm. This matters because a model can rely on sharpness it will not always get.

**Method** (`src/data/acquisition.py`, `src/data/calibrate_acquisition.py`):

1. Inside the brain, eroded by 4 voxels, measure the mean absolute second difference along each axis.
2. Divide by the sharpest axis. A small ratio means that axis is blurred.
3. Take the 6 sharpest training scans of each sequence (24 in total), blur them along a known axis by a
   known thickness from 1 to 12 mm, and fit the ratio-to-thickness curve on half of them.
4. Check the curve on the other half.

**Accuracy on the held-out half:** the blurred axis was identified every time from 1.5 mm upward, and the
median thickness error was 0.15 to 0.67 mm for thicknesses of 1.5 to 10 mm. Thicknesses beyond 12 mm are
reported as beyond the calibrated range. These are estimates under a simulated blur, not scanner metadata.

A sequence counts as "thick" from 2 mm.

| Sequence | Sharp | Blurred head to foot | Blurred front to back | Blurred left to right | Median estimate | 99th percentile (training) |
| --- | --- | --- | --- | --- | --- | --- |
| FLAIR | 292 | 904 | 37 | 18 | 3.8 mm | 8.0 mm |
| T1 | 678 | 539 | 4 | 30 | 1.4 mm | 6.8 mm |
| T1ce | 904 | 294 | 33 | 20 | 1.4 mm | 8.0 mm |
| T2 | 386 | 841 | 23 | 1 | 2.9 mm | 7.7 mm |

1,097 patients have at least one thick sequence; only 154 are sharp in all four.

The groups are spread similarly over the three parts (chi-square p of 0.18, 0.55, 0.10 and 0.11 for FLAIR,
T1, T1ce and T2), so the split was kept as it is.

## Why there are no position or orientation categories

All files already share one orientation and grid, so training separate models per position or orientation
would only divide the data. Instead:

- differences in head position and acquisition are simulated during training;
- tumor size and enhancement decide which patients are drawn more often;
- results are reported per group.

Tumor size and position come from the reference mask, which does not exist when the model is used. They are
**never** model inputs.

## Training cache

Notebook 2 prepares each training and validation patient once: the normalized sequences cropped to the
brain, the labels, and which slices of each plane contain tumor. It takes about 37 GB and is stored in
`%LOCALAPPDATA%\neurovision\lesion-cache` (change with `LESION_CACHE`), outside synced folders.
