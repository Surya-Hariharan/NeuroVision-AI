# NeuroVision AI documentation

Read in this order if you are new to the project.

1. [Dataset](dataset.md): what the model learns from.
2. [Architecture](architecture.md): how the model is built, trained, evaluated and used.
3. [Codebase](codebase.md): where everything lives.
4. [Web app and API](api.md): how to run and use the software.

For installation and a quick start, see the [project README](../README.md).

## Terms used throughout

| Term | Meaning |
| --- | --- |
| Study | The four MRI sequences of one patient at one time |
| Sequence | One kind of MRI contrast: FLAIR, T1, T1ce (T1 after contrast) or T2 |
| Whole tumor (WT) | Necrotic core, edema and enhancing tumor together |
| Tumor core (TC) | Necrotic core and enhancing tumor |
| Enhancing tumor (ET) | The part that takes up contrast agent |
| Dice | Overlap between prediction and reference: 0 is none, 1 is perfect |
| HD95 | 95th percentile of the distance between the two boundaries, in mm; smaller is better |
| Plane | Viewing direction: axial, coronal or sagittal |
