# NeuroVision AI

**Glioma segmentation on brain MRI, with a web app for research review**

NeuroVision takes four MRI sequences of one study (FLAIR, T1, T1 post-contrast and T2), segments the
tumor into three tissues, reports the volume and extent of each tumor region, warns when a study looks
unlike the training data, and shows the result on a three-plane viewer with a Grad-CAM++ heatmap.

> [!IMPORTANT]
> **Research use only.** The model is trained on BraTS 2021 glioma studies. It has not been tested on
> tumor-free scans or on data from outside that collection, it cannot rule out a tumor, and it needs
> external and clinical validation before any patient use.

## Documentation

| Document | What it explains |
| --- | --- |
| [Dataset](docs/dataset.md) | BraTS 2021, the patient split, labels, quality audit and how the scans were acquired |
| [Architecture](docs/architecture.md) | Preprocessing, network, augmentation, training, evaluation, inference and input checks |
| [Codebase](docs/codebase.md) | What every folder and file does, how data moves through them, and how to change things |
| [Web app and API](docs/api.md) | Running the app, every endpoint, settings, storage and security |

## Status

| | |
| --- | --- |
| Data pipeline, training, evaluation and web app | Implemented |
| Training run | 2 of 30 epochs completed |
| Held-out test evaluation | **Not yet run** |

Best checkpoint so far (epoch 2), scored on a fixed set of 64 **validation** patients:

| Region | Dice |
| --- | --- |
| Whole tumor | 0.908 |
| Tumor core | 0.811 |
| Enhancing tumor | 0.799 |

These numbers choose the checkpoint, so they are optimistic and are not a test result. The 188 test
patients are scored only by notebook 2's evaluation step, after training finishes.

## Requirements

- Python 3.11 with a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/). Developed on
  Windows 11 with an NVIDIA RTX 4060 Laptop GPU (8 GB). Training needs a CUDA GPU; analysis also runs on a CPU,
  more slowly.
- Node.js 20.19+ or 22.12+, for the website.
- About 40 GB of free disk for the training cache, in addition to the dataset.

## Setup

```powershell
conda create -n torch-gpu python=3.11
conda activate torch-gpu
# Install CUDA-enabled torch and torchvision from pytorch.org first, then:
python -m pip install -r requirements.txt
python -m ipykernel install --user --name torch-gpu --display-name torch-gpu
```

**Data.** Download the labeled BraTS 2021 Task 1 training cases and place each case folder in
`data/raw/brats2021/<case>/`. Then build the patient manifest with the project's fixed split, which is
stored in the git history:

```powershell
$assignments = Join-Path $env:TEMP 'neurovision-brats2021-assignments.json'
git show 2bf995f:data/splits.json | Set-Content -LiteralPath $assignments -Encoding utf8
python -m src.data.build_brats_index --assignments $assignments
```

**Encoder weights.** Download the pinned RadImageNet ResNet50 (the trainer verifies its SHA-256):

```powershell
New-Item -ItemType Directory -Force artifacts/pretrained | Out-Null
curl.exe --fail --location "https://huggingface.co/Lab-Rasool/RadImageNet/resolve/1c94f2700886f822c953989255e039352fba6c56/ResNet50.pt" --output artifacts/pretrained/radimagenet-resnet50.pt
```

## Train the model

Everything about the model is run from the notebooks, in order, with the **torch-gpu** kernel.

| Notebook | What it does |
| --- | --- |
| [1. Data exploration](notebooks/01_data_exploration.ipynb) | Audits the cohort, split, masks and image quality; measures how each scan was acquired; writes the calibration used for input checks (about 10 minutes for that part) |
| [2. Training](notebooks/02_lesion_training.ipynb) | Builds the cache (about 37 GB), trains with progress bars, plots curves, evaluates held-out patients and reports results per group |
| [3. Inference](notebooks/03_lesion_inference.ipynb) | Loads the saved model, segments a test patient and checks that the API returns the same mask |

The trained model is saved as `results/radimagenet_lesion/best.pt`. To continue an interrupted run, set
`resume=True` in notebook 2. On Windows each data-loading worker reserves about 2.6 GB of virtual memory;
if training stalls, close other heavy programs or lower `workers` to 1.

## Run the web app

From the repository root:

```powershell
python run.py          # builds the website and serves it with the API
```

Open <http://127.0.0.1:8000/>. While changing code, use `python run.py --dev` and open
<http://127.0.0.1:5173/>. The app works without a trained model for previewing scans.

| Page | What you do there |
| --- | --- |
| Home | Learn what the tool does and open a sample study |
| Review | Upload four volumes, preview them, analyze, inspect the tumor and heatmap, download mask and measurements |
| History | Search, rename, annotate, export and delete past analyses |
| Model | See validation or test scores, training curves and what the server has loaded |

**Accepted input:** four co-registered, skull-stripped NIfTI volumes of 240 × 240 × 155 voxels at 1 mm
(the BraTS grid), in any stored orientation, each under 40 MiB. Raw DICOM or unprocessed scans must first be
converted, co-registered, resampled to that grid and skull-stripped.

## Repository layout

```
run.py              starts the web app
src/lesion.py       preprocessing, geometry, prediction, checks, measurements, Grad-CAM++
src/models/         the segmentation network
src/training/       augmentation, training and evaluation
src/data/           patient manifest, audit, acquisition calibration, training cache
src/app/            FastAPI backend
frontend/           React and TypeScript website
notebooks/          the three notebooks above
configs/            saved acquisition calibration
docs/               documentation
```

`data/`, `artifacts/` and `results/` hold the dataset, weights, manifests, checkpoints and analysis
history. They are not stored in git.

## Limitations

- One source collection (BraTS 2021). The split separates patients, not hospitals, so it does not show how the
  model performs at an unseen site.
- Only glioma studies. There are no healthy or other-disease scans.
- Only prepared input on the BraTS grid.
- The header check catches swapped front-back and left-right axes, but not upside-down, front-back flipped or
  mirrored headers.
- Grad-CAM++ is a rough explanation of one axial slice, not a tumor outline or a measure of confidence.
- Volumes and extents come from the predicted mask and are not clinical measurements.

## References

- Baid U. et al. *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic
  Classification.* [arXiv:2107.02314](https://arxiv.org/abs/2107.02314), 2021.
- Menze B.H. et al. *The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS).* IEEE Transactions on
  Medical Imaging, 2015.
- Bakas S. et al. *Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels
  and radiomic features.* Scientific Data, 2017.
- Mei X. et al. *RadImageNet: An Open Radiologic Deep Learning Research Dataset for Effective Transfer
  Learning.* Radiology: Artificial Intelligence, 2022. [Repository](https://github.com/BMEII-AI/RadImageNet).
- Chattopadhay A. et al. *Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional
  Networks.* WACV, 2018.

## License

The code is under the [MIT License](LICENSE). The BraTS data and RadImageNet weights have their own terms,
which you must follow separately. Two interface components come from [React Bits](https://reactbits.dev).
