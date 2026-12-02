# NeuroVision AI

NeuroVision AI ranks axial FLAIR slices for research review within known glioma studies. A ResNet34 uses three adjacent slices and scores whether the center slice reaches **576 mm²** of reference mask coverage. The web app accepts a de-identified, BraTS-style FLAIR `.nii.gz` volume and previews the five highest-scoring slices.

## Train and run the FLAIR app

Use Python 3.11 and Node.js for the local application. Install a CUDA-enabled PyTorch build for GPU training, then install the Python dependencies with `python -m pip install -r requirements.txt`.

From the repository root, start the API in one terminal.

```powershell
python -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the frontend and open [FLAIR slice review](http://127.0.0.1:5173/diagnosis).

```powershell
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

The frontend calls FastAPI directly by default. For another API host, set `VITE_FLAIR_API_BASE_URL` before starting or building the frontend. FastAPI loads `results/flair_resnet34/model.pt` by default. Set `FLAIR_MODEL_PATH` to use a different checkpoint and restart the API.

### Train a new checkpoint

Use the patient indexes in `artifacts/dataset_split`. To rebuild missing indexes from the historical assignments, run this in PowerShell from the repository root.

```powershell
$assignments = Join-Path $env:TEMP 'neurovision-brats2021-assignments.json'
git show 2bf995f:data/splits.json | Set-Content -LiteralPath $assignments -Encoding utf8
python src/data/build_brats_index.py --assignments $assignments
```

Train one configuration and write the checkpoint to a fresh directory.

```powershell
python -m src.training.train_flair --device cuda --max-hours 10 --output results/flair_resnet34_next
```

The default run uses 10 epochs, an AdamW learning rate of `1e-4`, weight decay `1e-4`, dropout `0.2`, and classifier batch size 128. The frozen ImageNet encoder processes up to 32 slices at a time. Use `python -m src.training.train_flair --help` for overrides.

The 10-hour wall-clock limit covers preparation, training, held-out scoring, and checkpoint saving. The trainer reserves time for test evaluation and keeps the best completed epoch by validation average precision. The supervisor terminates a worker that reaches the hard deadline and returns exit code `124`. The progress bars show feature extraction, epoch and batch progress, validation, and test scoring.

| Training output | What it contains |
| --- | --- |
| `model.pt` | Model weights, normalization contract, and validation-selected score threshold |
| `metrics.json` | Hyperparameters, epoch history, held-out metrics, runtime, and CUDA memory reserved by PyTorch |
| `test_predictions.csv` | One score and reference label per patient and zero-based axial slice |

## Where to look when something goes wrong

| Symptom | Where to look |
| --- | --- |
| API reports the model is unavailable | Open [FLAIR readiness](http://127.0.0.1:8000/health/flair) and check the Uvicorn log for the checkpoint path and whether it loaded. |
| Upload is rejected | [Volume validation](src/app/flair_inference.py) checks file format and size. [Shared preprocessing](src/flair.py) checks the stored BraTS grid, affine, and usable foreground. |
| Scoring is slow | Use the API's preprocessing and model timing logs. The page shows total server processing time. |
| Scores are lower than expected | Use the [evaluation notebook](notebooks/03_model_evaluation.ipynb) to see false negatives and false positives by reference mask area, then find the affected patients. |
| Training is stalled | Read the latest progress stage and check the GPU with `nvidia-smi`. The final report records the time used and the selected epoch. |

## Source map

| Responsibility | Code |
| --- | --- |
| Validate BraTS cases and build plane indexes | [`src/data/build_brats_index.py`](src/data/build_brats_index.py) |
| Normalize FLAIR and stack consecutive axial slices | [`src/flair.py`](src/flair.py) |
| Define the ResNet34 backbone and classifier head | [`src/models/resnet_baseline.py`](src/models/resnet_baseline.py) |
| Read CLI settings and enforce the wall-clock limit | [`src/training/train_flair.py`](src/training/train_flair.py) |
| Train, select the epoch and threshold, and evaluate the test set | [`src/training/flair_trainer.py`](src/training/flair_trainer.py) |
| Load the checkpoint and serve volume scores | [`src/app/flair_inference.py`](src/app/flair_inference.py) |
| Upload a volume and review ranked slices | [`FlairSliceReview.tsx`](frontend/src/pages/FlairSliceReview.tsx) |

Earlier image-based inference and experimental models are available through their existing Python and Flask entry points. The [research architecture](docs/brats-model-architecture.md) describes the proposed volumetric, uncertainty, and explanation experiments.

## Notebooks

1. [BraTS data exploration and quality audit](notebooks/01_data_exploration.ipynb) checks all volumes and mask labels, split integrity, and slice-position bias. It includes training-only intensity samples and multiplanar overlays. The optional TCIA crosswalk manifest adds site coverage.
2. [Training with live progress](notebooks/02_model_training.ipynb)
3. [Held-out evaluation and error analysis](notebooks/03_model_evaluation.ipynb)
4. [Inference using the saved checkpoint](notebooks/04_model_inference.ipynb)

## BraTS 2021 dataset and orientation

The local source dataset contains the 1,251 labeled cases from the BraTS 2021 Task 1 training cohort. Each patient has FLAIR, T1, contrast-enhanced T1, T2, and a segmentation mask. The 875/188/188 train, validation, and test patient split is internal to that release. [BraTS challenge](https://www.med.upenn.edu/cbica/brats2021/) · [TCIA distribution and crosswalk](https://www.cancerimagingarchive.net/analysis-result/rsna-asnr-miccai-brats-2021/)

All 6,255 local volumes share a 240 × 240 × 155 grid with 1 mm isotropic voxels and an LPS stored orientation. Axial, coronal, and sagittal views in NiiVue are different views of that registered grid. The trained app uses axial FLAIR and expects that prepared grid. [NiiVue multiplanar layouts](https://niivue.com/docs/layouts/) · [BraTS benchmark](https://arxiv.org/html/2107.02314)

A zero or low slice score does not rule out tumor elsewhere in the volume. BraTS supports evaluating localization in known glioma studies. Patient-level screening would require genuine tumor-negative exams and evaluation in the intended workflow.

The software is available under the [MIT License](LICENSE). See the challenge documentation for dataset access, terms, and citations.
