# Codebase

## Map

```
Neurovision AI/
├── run.py                       start the web app
├── requirements.txt             Python packages (install CUDA PyTorch first)
├── configs/
│   └── acquisition_calibration.json   written by notebook 1, read by the app
├── notebooks/                   the entry points for data work and training
├── src/
│   ├── lesion.py                shared core
│   ├── models/lesion_segmenter.py
│   ├── training/
│   ├── data/
│   └── app/                     backend
├── frontend/                    website
├── docs/
├── data/        (not in git)    dataset
├── artifacts/   (not in git)    manifests, audits, encoder weights
└── results/     (not in git)    checkpoints and the analysis history
```

## How the pieces connect

```mermaid
flowchart TD
    raw[data/raw/brats2021] --> idx[build_brats_index] --> man[patients.csv]
    man --> nb1[Notebook 1] --> cal[acquisition_calibration.json]
    man --> nb2[Notebook 2] --> cache[Training cache] --> train[train_lesion] --> best[best.pt]
    best --> app[Backend] 
    cal --> app
    app <--> web[Website]
    core[lesion.py] -.used by.-> train
    core -.used by.-> app
```

`src/lesion.py` is the contract between training and serving: both prepare data and predict through it.
If you change preprocessing there, change `INTENSITY` or `PREPROCESSING`, rebuild the cache and retrain.

## Core and model

| File | Main contents |
| --- | --- |
| `src/lesion.py` | `prepare_study`, `prepare_labels`, cube and plane geometry, `slice_batch`, `predict_study`, `input_checks`, `measurements`, `lesion_gradcam`, and the constants `SEQUENCES`, `REGIONS`, `PLANES`, `PREPROCESSING` |
| `src/models/lesion_segmenter.py` | `LesionSegmenter`, `ARCHITECTURE`, the pinned weight hash |

Array order inside the model is **(Z, Y, X)**: head-foot, front-back, left-right. NIfTI files are (X, Y, Z).

## Data

| File | Responsibility |
| --- | --- |
| `src/data/build_brats_index.py` | Command-line tool that writes the patient manifest, summary and per-slice mask areas |
| `src/data/brats_eda.py` | Header audit, duplicate check, per-patient quality flags |
| `src/data/acquisition.py` | Directional sharpness, thick-slice simulation, thickness estimate |
| `src/data/calibrate_acquisition.py` | `calibrate()`: fits the thickness curve, validates the orientation checks, writes the calibration |
| `src/data/build_lesion_cache.py` | Preprocessed training cache |

## Training

| File | Responsibility |
| --- | --- |
| `src/training/augmentation.py` | 3D position and acquisition augmentation on the GPU |
| `src/training/train_lesion.py` | `TrainingSettings`, `train`, `evaluate_run`, loss and metrics |

Both are called from notebook 2:

```python
settings = TrainingSettings(epochs=30)
train(settings)          # best.pt, last.pt, history.json
evaluate_run(settings)   # postprocessing from validation, then the test set once
```

`train` refuses to overwrite an existing output folder unless `resume=True`.

## Backend (`src/app`)

| File | Responsibility |
| --- | --- |
| `main.py` | Creates the app, mounts the API under `/api`, serves the built website, checks host names |
| `config.py` | Every path and limit; environment overrides |
| `schemas.py` | The shape of every response |
| `lesion_inference.py` | Status, model, metrics and analysis endpoints; loads the checkpoint; one analysis at a time |
| `studies.py` | History endpoints |
| `database.py` | SQLite storage of the history |
| `samples.py` | Serves a few local test patients, from a fixed list |
| `system.py` | Health endpoint |

Notebook 3 calls `lesion_inference.checkpoint`, `load_model` and `analyze_lesion` directly, so keep those
names.

## Website (`frontend/src`)

React 18, TypeScript, Vite and Tailwind CSS. Routing with wouter, the MRI viewer with
[NiiVue](https://github.com/niivue/niivue), motion with framer-motion.

| File | Responsibility |
| --- | --- |
| `App.tsx` | Routes: `/`, `/review`, `/history`, `/model` |
| `pages/Home.tsx` | Landing page |
| `pages/Review.tsx` | Upload and review flow and its state |
| `pages/History.tsx` | Search, rename, notes, export, delete |
| `pages/Model.tsx` | Scores, charts, server details |
| `features/lesion.ts` | All API calls, shared types, file-name matching, CSV export |
| `features/Upload.tsx` | The four upload slots and sample studies |
| `features/VolumeViewer.tsx` | NiiVue viewer, tissue colors, heatmap |
| `features/Findings.tsx` | Warnings, volumes, extents, checks, downloads |
| `features/Charts.tsx` | SVG line chart |
| `components/layout.tsx` | Header, navigation, theme toggle |
| `components/motion.tsx` | Parallax background, scroll reveal, pointer-following buttons |
| `components/segments.tsx` | Segmented control with a gliding highlight |
| `components/GradientWaves.tsx`, `components/lattice-loader/` | Wave background and loader from React Bits |
| `index.css` | Light and dark color tokens, buttons, panels |

`components/ui/`, `hooks/use-mobile.tsx`, `hooks/use-toast.ts` and `lib/queryClient.ts` are scaffolding the
current pages do not use.

## Common changes

| To change | Edit |
| --- | --- |
| A response field | `src/app/schemas.py`, the endpoint, and the matching type in `frontend/src/features/lesion.ts` |
| A path or upload limit | `src/app/config.py` (and the 40 MB limit in `pages/Review.tsx`) |
| Colors | The variables at the top of `frontend/src/index.css` |
| Training length or rates | `TrainingSettings` in notebook 2 |
| The network | `lesion_segmenter.py`; give `ARCHITECTURE` a new name and retrain |

## Checks

There is no automated test suite. Before committing:

```powershell
cd frontend
npm run check     # TypeScript
npm run build
```

After changing the model or preprocessing, run notebook 3: its last cell confirms that the API and the
notebook produce the same mask.
