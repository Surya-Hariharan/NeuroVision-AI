# NeuroVision AI

**Axial FLAIR slice review for glioma research**

[![Model: ResNet34](https://img.shields.io/badge/Model-ResNet34-6D28D9?style=flat-square)](#model-and-results)
[![Dataset: BraTS 2021](https://img.shields.io/badge/Dataset-BraTS_2021-087E80?style=flat-square)](#data-and-quality-checks)
[![Runtime: FastAPI and Vite](https://img.shields.io/badge/Runtime-FastAPI_%2B_Vite-2563EB?style=flat-square)](#train-and-run-the-flair-app)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569?style=flat-square)](LICENSE)

[Quick start](#train-and-run-the-flair-app) · [Model and results](#model-and-results) · [Data and EDA](#data-and-quality-checks) · [Notebooks](#notebooks) · [Troubleshooting](#troubleshooting)

Upload a prepared, de-identified FLAIR `.nii.gz` volume. NeuroVision scores all **155 axial slices** and previews the **five highest-scoring**. Each prediction uses three adjacent slices and targets **at least 576 mm²** of reference mask on the center slice.

> [!IMPORTANT]
> This is a research tool for reviewing slices in known glioma studies. A low slice score cannot rule out a tumor. The app expects the prepared BraTS grid and has no patient-level screening validation.

## From scan to slice review

```mermaid
flowchart LR
    A["Prepared FLAIR<br/>NIfTI volume"] --> B["Check geometry<br/>Normalize foreground"]
    B --> C["Stack 3 adjacent<br/>axial slices"]
    C --> D["ResNet34<br/>Score each center slice"]
    D --> E["Review threshold<br/>Top 5 previews"]
    classDef input fill:#CCFBF1,stroke:#0F766E,color:#134E4A,stroke-width:2px
    classDef process fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A,stroke-width:2px
    classDef model fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95,stroke-width:2px
    classDef output fill:#DCFCE7,stroke:#15803D,color:#14532D,stroke-width:2px
    class A input
    class B,C process
    class D model
    class E output
```

The [architecture notes](docs/brats-model-architecture.md) explain the shared preprocessing, patient partitions, and proposed research experiments.

## Train and run the FLAIR app

Use Python 3.11 and Node.js. Install the [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/) if you plan to train on an NVIDIA GPU, then install the project dependencies from the repository root.

```powershell
python -m pip install -r requirements.txt
```

With a checkpoint available, run these commands in **two terminals**.

| API terminal · repository root | Web terminal · repository root |
| --- | --- |
| `python -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000` | `cd frontend`, then `npm ci` and `npm run dev -- --host 127.0.0.1` |

Open [FLAIR slice review](http://127.0.0.1:5173/diagnosis). Check [model readiness](http://127.0.0.1:8000/health/flair) if the app cannot score a volume.

<details>
<summary><strong>Train a new checkpoint</strong></summary>

The raw MRI files, generated indexes, and trained weights are stored locally. Put the BraTS case folders under `data/raw/brats2021/`. Reuse `artifacts/dataset_split` if it already exists, or rebuild it in PowerShell.

```powershell
$assignments = Join-Path $env:TEMP 'neurovision-brats2021-assignments.json'
git show 2bf995f:data/splits.json | Set-Content -LiteralPath $assignments -Encoding utf8
python src/data/build_brats_index.py --assignments $assignments
```

Use a fresh output directory for each run.

```powershell
python -m src.training.train_flair --device cuda --max-hours 10 --output results/flair_resnet34_next
```

The default is **10 epochs** with AdamW, learning rate `1e-4`, weight decay `1e-4`, dropout `0.2`, and classifier batch size **128**. The frozen ImageNet encoder processes up to **32 slices** at a time. Run `python -m src.training.train_flair --help` for overrides.

The wall-clock limit covers feature extraction, training, held-out evaluation, and checkpoint saving. The trainer reserves time for evaluation, selects the best completed epoch by validation average precision, and terminates a worker that reaches the hard deadline with exit code `124`.

| Output | Contents |
| --- | --- |
| `model.pt` | Weights, preprocessing version, and validation-selected threshold |
| `metrics.json` | Hyperparameters, epoch history, held-out metrics, elapsed time, and peak PyTorch CUDA memory reservation |
| `test_predictions.csv` | Score and reference label per patient and zero-based axial slice |

</details>

<details>
<summary><strong>Serve a different checkpoint or change the API host</strong></summary>

FastAPI loads `results/flair_resnet34/model.pt` by default. To serve the example training output, set the checkpoint path in the API terminal and restart the API.

```powershell
$env:FLAIR_MODEL_PATH = 'results/flair_resnet34_next/model.pt'
python -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000
```

The frontend calls FastAPI directly. Set `VITE_FLAIR_API_BASE_URL` before starting or building the frontend when the API is hosted elsewhere.

</details>

## Model and results

The served checkpoint uses an ImageNet-pretrained ResNet34 with a frozen backbone and a trained binary classifier head. The score threshold was selected on validation patients. Results below use the **188 held-out test patients and 29,140 axial slices** from the project’s patient split.

| Test metric | Served checkpoint |
| --- | ---: |
| AUROC | **0.975** |
| Average precision | **0.945** |
| Slice sensitivity | **92.3%** |
| Slice specificity | **91.1%** |

<details>
<summary><strong>Where the model misses and what training costs</strong></summary>

Sensitivity was **78.3%** when the reference area was **576 to under 1,152 mm²**, and **96.6%** at **1,152 mm² or more**. The [held-out evaluation notebook](notebooks/03_model_evaluation.ipynb) breaks down these errors by mask area and identifies cases for review.

A separate 10-epoch runtime check finished in **2 minutes 9 seconds** on an RTX 4060 Laptop GPU, including preparation, evaluation, and saving. PyTorch peak reserved GPU memory was **374 MiB**. This is a measured run on one machine.

</details>

## Data and quality checks

The project starts from the **1,251 labeled cases** in the BraTS 2021 Task 1 training cohort. Each case has FLAIR, T1, contrast-enhanced T1, T2, and a segmentation mask. The app expects **240 × 240 × 155** voxels, **1 mm** isotropic spacing, and the prepared **LPS** orientation. Axial, coronal, and sagittal views are reformats of this registered grid. [BraTS challenge](https://www.med.upenn.edu/cbica/brats2021/) · [TCIA distribution and crosswalk](https://www.cancerimagingarchive.net/analysis-result/rsna-asnr-miccai-brats-2021/) · [NiiVue viewing planes](https://niivue.com/docs/layouts/)

| Internal protocol | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Patient split used by the served checkpoint | 875 | 188 | 188 |
| Site-held-out split for separate generalization experiments | 724 | 145 | 382 |

<details>
<summary><strong>Explore the dataset audit findings</strong></summary>

- All **6,255 NIfTI files** matched the prepared grid. All **1,251 masks** passed the label and volume checks. The byte-level check found no exact duplicates within a sequence.
- **23 of 24** sites appear in multiple partitions of the patient protocol. The site-held-out protocol has **zero** site overlap.
- **16,132** training axial slices intersect a mask below the area cutoff. Slice position alone reached **0.867 validation AUROC** on the axial task, making it a meaningful comparison for an image model.
- Intensity checks used **24 training cases per MRI sequence**. Representative training overlays show alignment across sequences and planes.

[Open the BraTS data exploration notebook](notebooks/01_data_exploration.ipynb)

</details>

## Notebooks

| Notebook | Use it to |
| --- | --- |
| [Data exploration and quality audit](notebooks/01_data_exploration.ipynb) | Inspect geometry, mask labels, site coverage, intensity samples, and positional bias |
| [Training with live progress](notebooks/02_model_training.ipynb) | Set the time budget and hyperparameters, track epochs, and inspect the selected checkpoint |
| [Held-out evaluation](notebooks/03_model_evaluation.ipynb) | Review ROC and precision–recall curves, the confusion matrix, and missed slices |
| [Saved-model inference](notebooks/04_model_inference.ipynb) | Score a prepared volume with the same inference code as the API |

## Troubleshooting

<details>
<summary><strong>Find the relevant code, logs, or report</strong></summary>

| Symptom | Where to look |
| --- | --- |
| Checkpoint unavailable | Open [model readiness](http://127.0.0.1:8000/health/flair), then check the checkpoint path in the Uvicorn log. |
| Volume rejected | [Upload validation](src/app/flair_inference.py) checks format and size. [Shared preprocessing](src/flair.py) checks geometry, affine, and foreground. |
| Slow scoring | The API logs separate preprocessing and model timings. The browser shows total server processing time. |
| Unexpected scores | The [evaluation notebook](notebooks/03_model_evaluation.ipynb) groups threshold errors by mask area and patient. |
| Stalled training | Check the progress stage and GPU activity with `nvidia-smi`. Inspect elapsed time and the selected epoch in `metrics.json`. |

</details>

<details>
<summary><strong>Source map</strong></summary>

| Responsibility | Implementation |
| --- | --- |
| Patient partitions and plane indexes | [`src/data/build_brats_index.py`](src/data/build_brats_index.py) |
| Geometry, mask, and index audit | [`src/data/brats_eda.py`](src/data/brats_eda.py) |
| Shared normalization and axial stacks | [`src/flair.py`](src/flair.py) |
| ResNet34 backbone and classifier | [`src/models/resnet_baseline.py`](src/models/resnet_baseline.py) |
| Training settings and deadline | [`src/training/train_flair.py`](src/training/train_flair.py) |
| Training, checkpoint selection, and held-out scoring | [`src/training/flair_trainer.py`](src/training/flair_trainer.py) |
| FastAPI volume inference | [`src/app/flair_inference.py`](src/app/flair_inference.py) |
| Volume upload and slice review | [`FlairSliceReview.tsx`](frontend/src/pages/FlairSliceReview.tsx) |

</details>

The software is released under the [MIT License](LICENSE). See the [BraTS challenge documentation](https://www.med.upenn.edu/cbica/brats2021/) for dataset access, terms, and citations.
