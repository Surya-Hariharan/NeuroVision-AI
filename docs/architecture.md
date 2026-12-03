# Architecture

## Overview

```mermaid
flowchart LR
    A[Four NIfTI volumes] --> B[Normalize each sequence]
    B --> C[224 mm cube around the brain]
    C --> D1[Axial slices]
    C --> D2[Coronal slices]
    C --> D3[Sagittal slices]
    D1 --> N[One shared network]
    D2 --> N
    D3 --> N
    N --> F[Average the three probability volumes]
    F --> M[Tumor mask]
    M --> R[Volumes, extents, checks, Grad-CAM++]
```

The model is **2.5D**: it predicts one slice at a time while seeing that slice's two neighbors.

| Identifier | Value |
| --- | --- |
| Architecture | `radimagenet-resnet50-unet-2.5d-v2` |
| Preprocessing | `brats2021-4seq-zscore-p9995-v3-cube224-planes-v4` |

Both are stored in every checkpoint, and the app refuses a checkpoint that does not match.

## Preprocessing

The same function, `prepare_study` in `src/lesion.py`, is used for training and for the app.

1. **Check the grid.** After reorienting to RAS from the file header, each volume must be 240 × 240 × 155 at
   1 mm, with millimetre units, and all four must share one position in space.
2. **Normalize each sequence** over its brain (non-zero) voxels: subtract the mean, divide by the standard
   deviation.
3. **Clip** to between -5 and the 99.95th percentile. Only the extreme top is cut, because tumor signal on
   FLAIR and T1ce often exceeds 5 standard deviations. Background stays zero.
4. **Place a 224 mm cube** centered on the brain's bounding box, padded with zeros. Every BraTS brain fits.
5. **Cut slices** in any of the three planes. For each slice, stack it with its two neighbors from all four
   sequences: 3 × 4 = **12 channels** of 224 × 224.

## Network

`src/models/lesion_segmenter.py`: a ResNet50 encoder pretrained on radiology images
([RadImageNet](https://github.com/BMEII-AI/RadImageNet)) with a U-Net decoder. 28.1 million parameters,
of which 23.5 million are in the encoder.

| Stage | Output channels | Size |
| --- | --- | --- |
| Input | 12 | 224 |
| Adapter, 1 × 1 convolution | 3 | 224 |
| Encoder stem | 64 | 112 |
| Encoder stages 1 to 4 | 256, 512, 1024, 2048 | 56, 28, 14, 7 |
| Bridge | 256 | 7 |
| Decoder, each step fusing a skip connection | 192, 128, 96, 64 | 14, 28, 56, 112 |
| Final step, fused with features taken directly from the 12 inputs | 32 | 224 |
| Output | 4 classes | 224 |

Design choices:

- **Adapter.** RadImageNet expects three channels. The 1 × 1 adapter starts as the average of the four
  sequences for each neighbor slice, then learns its own mix.
- **Pinned weights.** The encoder file is checked against a fixed SHA-256 before use.
- **Frozen BatchNorm statistics** in the encoder, because slices from only a few patients per batch give poor
  estimates. The encoder's weights are still trained, at a lower rate.
- **GroupNorm** in the new layers, which does not depend on batch size.
- **Full-resolution skip** from the raw channels, so boundaries are predicted at input resolution.
- **Deep supervision:** two extra output heads at 1/4 and 1/2 resolution, used only in training.

## Sampling

`src/training/train_lesion.py`. Each epoch:

- every training patient gets 3 draws of 4 slices; patients without enhancing tumor, or in the smallest size
  quartile, get 6;
- each draw uses one plane: axial 50%, coronal 25%, sagittal 25%;
- each slice comes from the tumor-containing slices with probability two thirds;
- a batch is 4 draws in shuffled order, so usually from 4 different patients: 16 slices in all.

With the current split this is 832 steps per epoch.

## Augmentation

`src/training/augmentation.py`, run on the GPU on the 3D brain box, so slices in any plane stay anatomically
consistent. Labels get the same geometry with nearest-neighbor sampling and are never blurred.

| Change | Range | How often |
| --- | --- | --- |
| Left-right mirror | | 50% |
| Rotation about each of the three axes | ±15° | 80% (with scale and shift) |
| Scale | 0.9 to 1.1 | 80% |
| Shift along each axis | ±10 mm | 80% |
| Thick-slice simulation along a random axis | 2 to 8 mm | 50% of each sequence |
| Smooth bias field | | 50% of each sequence |
| Gamma | 0.7 to 1.5 | 30% of each sequence |
| Noise | up to 0.1 standard deviations | 30% of each sequence |
| Gain and offset | 0.9 to 1.1, ±0.1 | always |

## Training

| Setting | Value |
| --- | --- |
| Loss | Cross-entropy + (1 − mean soft Dice of WT, TC and ET) |
| Deep supervision weights | 1 (full), 0.25 (1/4), 0.5 (1/2), divided by 1.75 |
| Optimizer | AdamW, weight decay 1e-4 |
| Learning rate | Encoder 5e-5, everything else 5e-4 |
| Schedule | Linear warmup over 500 steps, then cosine decay to 1% |
| Precision | Mixed, with gradient scaling; gradient norm clipped at 12 |
| Epochs | 30 by default |
| Seed | 42 |

After each epoch the model segments 64 validation patients, chosen to cover enhancement presence and tumor
size. The checkpoint with the best mean Dice over the three regions is kept.

| File in `results/radimagenet_lesion/` | Contents |
| --- | --- |
| `best.pt` | Best model; the one the app loads |
| `last.pt` | Full training state, for resuming |
| `history.json` | Loss and validation Dice per epoch |
| `settings.json` | Settings, written when training finishes |

## Evaluation

`evaluate_run` in notebook 2:

1. segments all 188 validation patients with `best.pt`;
2. chooses the **smallest enhancing region to keep** from 0 to 1,000 voxels (smaller ones are relabelled as
   core);
3. sets the **plane-disagreement warning level** at the 95th percentile of validation;
4. stores both in `best.pt`;
5. scores the 188 test patients once.

Reported per region: mean and median Dice, mean volume error, false-positive volume on tumor-free slices,
cases wrongly given a region that is absent, and mean HD95. Individual cases also record extent errors. Dice
is also broken down by tumor size, enhancement, side, file type, brain-mask mismatch and acquisition. Results
go to `metrics.json`, `validation_cases.json` and `test_cases.json`.

## Inference

`predict_study` in `src/lesion.py`:

1. predict every brain-containing slice in each of the three planes;
2. map each plane's probabilities back into the cube and average them;
3. take the most probable class, and set everything outside the brain to background;
4. apply the small-enhancement rule, if evaluation has chosen one;
5. compute **plane disagreement**: 1 − (intersection ÷ union) of the whole-tumor masks of the three planes.

**Measurements.** Volume is voxel count times voxel volume. Extent is the span of the whole region along the
left-right, front-back and head-foot axes, including all separate pieces. It is not a clinical diameter.

## Input checks

Warnings never block an analysis. Thresholds come from `configs/acquisition_calibration.json`.

| Check | Warns when | Evidence |
| --- | --- | --- |
| Header orientation | The brain is not longer front to back than left to right | True for 99.92% of real studies; catches 99.92% of swapped axes |
| Skull stripping | Brain volume is outside 0.9 × to 1.1 × the training range (823 to 2,008 mL), or the brain touches the image edge | No training study touches the edge |
| Slice thickness, per sequence | Estimate exceeds the thickest 1% of training, or the calibrated range | See [dataset](dataset.md#how-the-scans-were-acquired) |
| Plane agreement | Disagreement is above 95% of validation studies | Active only after evaluation |

A second orientation check (more brain above the middle than below) was rejected: it holds for only 94.72% of
real studies, below the 99% needed. As a result **upside-down, front-back flipped and mirrored headers are not
detected**.

## Explanation (Grad-CAM++)

`lesion_gradcam` explains the whole-tumor score on the one axial slice with the most predicted tumor. It uses
the decoder features at 1/8 resolution (128 channels, 28 × 28) and the margin between tumor and background
scores within the predicted area. The map is limited to brain voxels and scaled to its own maximum; the
viewer hides values under 30% of that peak.

It shows what influenced the score. It is not a tumor outline, and its brightness is not a probability.
