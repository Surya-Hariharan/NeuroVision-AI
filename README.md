# NeuroVision AI

**Glioma segmentation on brain MRI for research review**

Upload four prepared MRI sequences of one study (FLAIR, T1, T1 post-contrast and T2). NeuroVision segments
the whole tumor, tumor core and enhancing tumor, reports each region's volume and extent, and shows a
Grad-CAM++ heatmap in a three-plane MRI viewer.

> [!IMPORTANT]
> Research use only. The model is trained on BraTS 2021 glioma studies, so it has not been tested on
> tumor-free scans or on data from other hospitals. It needs external and clinical validation before any
> patient use.

## Workflow

Everything is run from the notebooks, in order. Use a Python 3.11 environment with CUDA-enabled PyTorch
(the notebooks assume a kernel called **torch-gpu**).

| Notebook | What it does |
| --- | --- |
| [1. Data exploration](notebooks/01_data_exploration.ipynb) | Checks the cohort, split, masks and image quality; measures how each scan was acquired; writes the calibration the app uses for input checks |
| [2. Training](notebooks/02_lesion_training.ipynb) | Trains the model with epoch and batch progress bars, plots learning curves, evaluates held-out patients, reports results per group |
| [3. Inference](notebooks/03_lesion_inference.ipynb) | Loads the saved model, segments a test patient, and checks the web API returns the same mask |

The trained model is saved as `results/radimagenet_lesion/best.pt`, which the web app loads.

### One-time setup

```powershell
conda activate torch-gpu
python -m pip install -r requirements.txt

# BraTS 2021 Task 1 training cases go in data/raw/brats2021/<case>/.
# Build the patient manifest with the project's fixed train/validation/test split:
$assignments = Join-Path $env:TEMP 'neurovision-brats2021-assignments.json'
git show 2bf995f:data/splits.json | Set-Content -LiteralPath $assignments -Encoding utf8
python src/data/build_brats_index.py --assignments $assignments

# Pinned RadImageNet ResNet50 encoder weights (the trainer checks the SHA-256):
New-Item -ItemType Directory -Force artifacts/pretrained | Out-Null
curl.exe --fail --location "https://huggingface.co/Lab-Rasool/RadImageNet/resolve/1c94f2700886f822c953989255e039352fba6c56/ResNet50.pt" --output artifacts/pretrained/radimagenet-resnet50.pt
```

### Run the web app

From the repository root, in the same Python environment:

```powershell
python run.py
```

This builds the website and serves it with the API at <http://127.0.0.1:8000/>. While changing code, use
`python run.py --dev` and open <http://127.0.0.1:5173/>; both parts reload on their own.

The app has a home page, the scan review, a searchable history of analyses and a model page. API
documentation is at <http://127.0.0.1:8000/api/docs>.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Server, checkpoint, calibration and history state |
| `GET /api/lesion/status`, `/model`, `/metrics` | Checkpoint availability, loaded model, training and test results |
| `POST /api/lesion/analyze` | Segment one study (`flair`, `t1`, `t1ce`, `t2`) |
| `GET /api/studies` | History, newest first (`search`, `limit`, `offset`) |
| `GET`, `PATCH`, `DELETE /api/studies/{id}` | Read, rename or annotate, and delete one analysis |
| `GET /api/samples`, `/api/samples/{id}/{sequence}` | A few local test patients, to try the app |

The history is a SQLite file, `results/neurovision.db`, holding measurements and notes but no images.
Settings can be changed with `LESION_MODEL_PATH`, `LESION_HISTORY_DB`, `LESION_SAMPLE_ROOT` and
`ALLOWED_HOSTS`. The server has no sign-in, so it listens only on this computer.

## Data

1,251 labeled BraTS 2021 patients, split by patient into 875 train, 188 validation and 188 test. Each
study is stored on the same 240 × 240 × 155 grid at 1 mm, but the original scans were not acquired the
same way. Most patients have at least one sequence that is blurred along one axis, from thick slices or
acquisition in another plane, and which axis differs by sequence. Notebook 1 measures this for every
scan and checks that these groups are balanced across the split.

The split is not divided by position, orientation or acquisition. Those properties are used to sample
rare cases more often and to report results per group, but never as model inputs. Tumor size and
position come from the reference mask, which does not exist when the model is used.

## Model

- **Input:** for one slice, the slice and its two neighbors from all four sequences (12 channels, 224 × 224
  at 1 mm). Each sequence is z-scored over the brain and clipped above at its 99.95th percentile.
- **Network:** pinned [RadImageNet](https://github.com/BMEII-AI/RadImageNet) ResNet50 encoder with
  frozen BatchNorm statistics, behind a learned 1×1 input adapter. A U-Net decoder adds skip connections
  down to full resolution, with deep supervision during training.
- **Planes:** trained on axial, coronal and sagittal slices of a 224 mm cube centered on the brain. At
  inference the three planes' probabilities are averaged. When the planes disagree more than on 95% of
  validation studies, the app shows a warning.
- **Position and acquisition:** every training draw tilts, rolls and shifts the head in 3D by up to
  ±15° and ±10 mm, and simulates thick slices of 2–8 mm along a random axis on some sequences. It also
  adds bias field, gamma and noise.
- **Training:** cross-entropy plus soft Dice on the three tumor regions. Mixed-precision AdamW (encoder
  5e-5, decoder 5e-4) with warmup and cosine decay. Batches mix patients, and patients with no enhancing
  tumor or the smallest tumors are drawn twice. The best epoch is chosen on 64 validation patients.
- **Evaluation:** Dice, HD95, volume and extent errors, false positives, and Dice per group (tumor size,
  enhancement, side, file type, acquisition type). Validation chooses the postprocessing; the test set is
  scored once.

## Input checks in the app

The app accepts prepared NIfTI only: four co-registered, skull-stripped 1 mm volumes, in any stored
orientation. It warns, without blocking, when:
- a sequence looks thicker-sliced than the training data;
- the brain volume suggests the study is not skull-stripped;
- the header orientation looks wrong, using checks that notebook 1 validated;
- the three planes disagree.

Raw DICOM or unprocessed scans must first be converted, co-registered, resampled to 1 mm and
skull-stripped.

## Source map

| File | Responsibility |
| --- | --- |
| [src/lesion.py](src/lesion.py) | Shared preprocessing, plane geometry, prediction, input checks, measurements, Grad-CAM++ |
| [src/models/lesion_segmenter.py](src/models/lesion_segmenter.py) | RadImageNet ResNet50 U-Net |
| [src/training/train_lesion.py](src/training/train_lesion.py) | Training loop, evaluation and metrics |
| [src/training/augmentation.py](src/training/augmentation.py) | 3D position and acquisition augmentation |
| [src/data/acquisition.py](src/data/acquisition.py) · [calibrate_acquisition.py](src/data/calibrate_acquisition.py) | Acquisition estimate and its calibration |
| [src/data/build_lesion_cache.py](src/data/build_lesion_cache.py) | Preprocessed training cache |
| [src/data/brats_eda.py](src/data/brats_eda.py) · [build_brats_index.py](src/data/build_brats_index.py) | Data audit and patient manifest |
| [run.py](run.py) | Starts the web app |
| [src/app](src/app) | API: settings, response shapes, analysis, history database, samples, health |
| [frontend/src/pages](frontend/src/pages) · [features](frontend/src/features) | Home, upload and review (NiiVue viewer, findings), history and model pages, in light and dark themes |
