# NeuroVision AI

**MRI lesion review and axial FLAIR slice scoring for glioma research**

[![Model: ResNet34](https://img.shields.io/badge/Model-ResNet34-6D28D9?style=flat-square)](#model-and-results)
[![Dataset: BraTS 2021](https://img.shields.io/badge/Dataset-BraTS_2021-087E80?style=flat-square)](#data-and-quality-checks)
[![Runtime: FastAPI and Vite](https://img.shields.io/badge/Runtime-FastAPI_%2B_Vite-2563EB?style=flat-square)](#train-and-run-the-flair-app)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569?style=flat-square)](LICENSE)

[MRI lesion review](#mri-lesion-review) · [Quick start](#train-and-run-the-flair-app) · [Model and results](#model-and-results) · [Data and EDA](#data-and-quality-checks) · [Notebooks](#notebooks) · [Troubleshooting](#troubleshooting)

Upload a prepared, de-identified FLAIR `.nii.gz` volume. NeuroVision scores all **155 axial slices** and previews the **five highest-scoring**. Each prediction uses three adjacent slices and targets **at least 576 mm²** of reference mask on the center slice.

> [!IMPORTANT]
> This is a research tool for reviewing slices in known glioma studies. A low slice score cannot rule out a tumor. The app expects the prepared BraTS grid and has no patient-level screening validation.

## MRI lesion review

Open **/lesion-review** to view FLAIR, T1, T1 post-contrast and T2 in axial, coronal and sagittal planes. The viewer opens local NIfTI files in the browser. **Analyze study** sends all four volumes to FastAPI. Use de-identified studies prepared to match BraTS, including co-registration, skull stripping, and 1 mm isotropic spacing. The lesion workflow is for research review. It needs external and clinical validation before patient use.

Run the notebooks in order: [01 EDA and case audit](notebooks/01_data_exploration.ipynb), [05 training](notebooks/05_lesion_segmentation.ipynb) with epoch and batch progress bars, then [06 inference](notebooks/06_lesion_inference.ipynb), which loads the saved model and checks that the web API returns the same mask. Install the repo dependencies in a Python 3.11 environment with a CUDA-enabled PyTorch 2.3 or newer, build the patient manifest using the data setup below, and download the pinned [PyTorch conversion of the RadImageNet ResNet50 encoder](https://huggingface.co/Lab-Rasool/RadImageNet/blob/1c94f2700886f822c953989255e039352fba6c56/ResNet50.pt). The trainer checks the SHA-256 and loads each encoder parameter. See the [RadImageNet project](https://github.com/BMEII-AI/RadImageNet) for the original release.

```powershell
conda activate torch-gpu
New-Item -ItemType Directory -Force artifacts/pretrained | Out-Null
curl.exe --fail --location "https://huggingface.co/Lab-Rasool/RadImageNet/resolve/1c94f2700886f822c953989255e039352fba6c56/ResNet50.pt" --output artifacts/pretrained/radimagenet-resnet50.pt
python -m src.data.build_lesion_cache
python -m src.training.train_lesion --hours 10
```

**Preprocessing.** Each sequence is z-scored over its brain voxels, clipped below at -5 and above at its own 99.95th percentile, so bright tumor signal is kept. Studies are cropped to a native 1 mm window of 224 (front–back) × 192 (left–right) voxels centered on the brain. The cache holds the preprocessed train and validation studies in `%LOCALAPPDATA%/neurovision/lesion-cache` (set `LESION_CACHE` to move it).

**Model.** The 2.5D model stacks three adjacent axial slices for each of four sequences (12 channels). A learned 1×1 adapter feeds the RadImageNet ResNet50 encoder, whose BatchNorm statistics stay frozen. A U-Net decoder with two-convolution GroupNorm blocks fuses skip connections at 1/16, 1/8, 1/4 and 1/2 resolution and a full-resolution input branch. Auxiliary heads at 1/4 and 1/2 resolution add deep supervision during training. The loss combines cross-entropy and soft Dice on whole tumor, tumor core and enhancing tumor.

**Training.** Batches of 16 slice stacks mix patients. Each patient draw contributes eight tumor-containing and four other brain slices; patients without enhancing tumor or in the smallest volume quartile are drawn twice. Augmentation applies rotation up to ±15°, scaling of 0.9–1.1, small translation, left–right flip, and a separate intensity gain and offset per sequence. Mixed-precision AdamW starts at 5e-5 for the encoder and 5e-4 for the rest, with 500-step warmup, per-step cosine decay and gradient clipping at norm 12. `--epochs` (default 30) is an upper bound; the schedule shortens so held-out evaluation fits within `--hours`. `--resume` continues an interrupted run from `last.pt`.

**Evaluation.** The best epoch is chosen by whole-study Dice on 64 validation patients spread over enhancement status and volume quartile. After training, the smallest allowed enhancing-tumor size is chosen on all validation patients, then the test patients are evaluated once. Metrics include Dice, symmetric HD95 on paired nonempty regions, volume and extent errors, false positives on tumor-free slices and absent regions, and Dice per group (volume quartile, enhancement, side, file type, brain-mask mismatch).

The backend loads `results/radimagenet_lesion/best.pt` and refuses checkpoints made with other preprocessing. Set `LESION_MODEL_PATH` to load a checkpoint from another run directory. Start FastAPI with `python -X utf8 -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000` and Vite with `npm --prefix frontend run dev`.

The mask gives whole tumor, tumor core and enhancing tumor volume in mL and their left–right, anterior–posterior and inferior–superior extents in mm. Extents span each predicted region, including disconnected foci, and are distinct from clinical response diameters. [Grad-CAM++](https://arxiv.org/abs/1710.11063) uses a first-gradient approximation to render a separate heatmap of the whole-tumor score from the 1/8-resolution decoder features, shown on brain voxels of the axial slice with the largest predicted area. BraTS supports segmentation evaluation in prepared glioma cases. Hospital deployment needs validation on representative local protocols and cases, including tumor-negative scans and inputs outside the trained distribution.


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

Start with **Train your first checkpoint** below. Once the checkpoint is saved, run these commands in **two terminals**.

| API terminal · repository root | Web terminal · repository root |
| --- | --- |
| `python -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000` | `cd frontend`, then `npm ci` and `npm run dev -- --host 127.0.0.1` |

Open [FLAIR slice review](http://127.0.0.1:5173/diagnosis). Check [model readiness](http://127.0.0.1:8000/health/flair) if the app cannot score a volume.

<details>
<summary><strong>Train your first checkpoint</strong></summary>

Put the raw BraTS case folders under `data/raw/brats2021/`. Build the patient and slice indexes from the repository root in PowerShell. If `artifacts/dataset_split` already exists for this dataset, reuse it.

```powershell
$assignments = Join-Path $env:TEMP 'neurovision-brats2021-assignments.json'
git show 2bf995f:data/splits.json | Set-Content -LiteralPath $assignments -Encoding utf8
python src/data/build_brats_index.py --assignments $assignments
```

For the first run, use the path that the app and notebooks expect. Choose a fresh output directory for later runs to keep the earlier checkpoints.

```powershell
python -m src.training.train_flair --device cuda --max-hours 10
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

FastAPI loads `results/flair_resnet34/model.pt` by default. For a later run saved elsewhere, set the checkpoint path in the API terminal and restart the API.

```powershell
$env:FLAIR_MODEL_PATH = 'results/flair_resnet34_next/model.pt'
python -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000
```

The frontend calls FastAPI directly. Set `VITE_FLAIR_API_BASE_URL` before starting or building the frontend when the API is hosted elsewhere.

</details>

## Model and results

The workflow trains a binary classifier head on a frozen ImageNet-pretrained ResNet34 backbone. Validation patients determine the checkpoint and score threshold. Training evaluates the selected model on held-out patients and writes AUROC, average precision, slice sensitivity, and slice specificity to `metrics.json`. Use the [held-out evaluation notebook](notebooks/03_model_evaluation.ipynb) to inspect your run's curves, confusion matrix, and errors by mask area.

## Data and quality checks

The project starts from the **1,251 labeled cases** in the BraTS 2021 Task 1 training cohort. Each case has FLAIR, T1, contrast-enhanced T1, T2, and a segmentation mask. The app expects **240 × 240 × 155** voxels, **1 mm** isotropic spacing, and the prepared **LPS** orientation. Axial, coronal, and sagittal views are reformats of this registered grid. [BraTS challenge](https://www.med.upenn.edu/cbica/brats2021/) · [TCIA distribution and crosswalk](https://www.cancerimagingarchive.net/analysis-result/rsna-asnr-miccai-brats-2021/) · [NiiVue viewing planes](https://niivue.com/docs/layouts/)

| Internal protocol | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Patient split used by the default trainer | 875 | 188 | 188 |
| Site-held-out split for separate generalization experiments | 724 | 145 | 382 |

<details>
<summary><strong>Run the dataset quality audit</strong></summary>

The notebook checks NIfTI geometry, mask values and volumes, byte-identical files, and patient split integrity. It shows training overlays, summarizes sampled intensity distributions, and measures how accurately slice position alone predicts the label. Site coverage is included when the optional TCIA crosswalk manifest is available.

[Open the BraTS data exploration notebook](notebooks/01_data_exploration.ipynb)

</details>

## Notebooks

On a fresh checkout, generate the patient indexes first, then run the notebooks in this order.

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
