<div align="center">

<img src="docs/images/banner.svg" alt="NeuroVision AI: see the tumor, measure it, question it" width="100%">

<br>

![Research use only](https://img.shields.io/badge/Research_use_only-not_a_medical_device-B45309?style=for-the-badge)
![Training](https://img.shields.io/badge/Model-training_2%2F30_epochs-2747D6?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-1B7A4B?style=for-the-badge)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?logo=typescript&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind-3-06B6D4?logo=tailwindcss&logoColor=white)

### [✨ Features](#-what-you-get) &nbsp;·&nbsp; [🖼️ Tour](#️-take-the-tour) &nbsp;·&nbsp; [🧠 How it works](#-how-it-works) &nbsp;·&nbsp; [🚀 Quick start](#-quick-start) &nbsp;·&nbsp; [📊 Results](#-where-the-model-stands) &nbsp;·&nbsp; [📚 Docs](#-go-deeper)

</div>

<br>

## 💡 The pitch

Outlining a glioma across four MRI sequences and 155 slices is slow work, and a mask on its own is hard to trust.

**NeuroVision AI turns four scans into a reviewable answer:** a three-tissue tumor mask on a three-plane viewer,
volumes and extents you can export, **warnings when a study looks unlike what the model learned from**, and a
heatmap to question the result with. It runs on your own computer.

<div align="center">

<img src="docs/images/viewer.png" alt="Review screen: a brain MRI in three planes with the predicted tumor in three colors, beside tumor volumes and region sizes" width="100%">

<sub>The review screen on BraTS 2021 case BraTS2021_00002, using the epoch-2 model.</sub>

</div>

## ✨ What you get

<table>
<tr>
<td width="33%" valign="top">

### 🎯 Three-tissue mask
Enhancing tumor, necrotic or non-enhancing core and edema. Show or hide each one, then download it as NIfTI.

</td>
<td width="33%" valign="top">

### 📏 Instant measurements
Volume and left-right, front-back and head-foot extent for whole tumor, tumor core and enhancing tumor. Export as CSV.

</td>
<td width="33%" valign="top">

### 🚦 Honest input checks
Flags odd orientation, skull-stripping problems and thick slices, so you know when to be careful.

</td>
</tr>
<tr>
<td valign="top">

### 🔥 Grad-CAM++
See what raised the tumor score on the slice with the most predicted tumor.

</td>
<td valign="top">

### 🗂️ Searchable history
Rename, annotate, search and export past analyses. Images are never stored.

</td>
<td valign="top">

### 🔒 Local by design
Your scans go to a server on your own machine. No cloud account needed.

</td>
</tr>
</table>

<div align="center">

![Enhancing tumor](https://img.shields.io/badge/●-Enhancing_tumor-EFB13D?style=flat-square&labelColor=EFB13D)
![Core](https://img.shields.io/badge/●-Necrotic_/_non--enhancing_core-31CACA?style=flat-square&labelColor=31CACA)
![Edema](https://img.shields.io/badge/●-Edema-5F97FF?style=flat-square&labelColor=5F97FF)

</div>

## 🖼️ Take the tour

> 👇 **Click a section to open it.**

<details open>
<summary><b>🌊 &nbsp;Home</b> &nbsp;— a calm start, with parallax waves</summary>
<br>
<img src="docs/images/home.png" alt="Home page with a large headline over blue three-dimensional waves" width="100%">
</details>

<details>
<summary><b>📤 &nbsp;Upload</b> &nbsp;— drop four files, or load a sample study</summary>
<br>
<img src="docs/images/upload.png" alt="Upload screen with a large drop area and one slot for each of the four MRI sequences" width="100%">
</details>

<details>
<summary><b>🗂️ &nbsp;History</b> &nbsp;— find, rename and annotate past analyses</summary>
<br>
<img src="docs/images/history.png" alt="History page with a search field and a saved analysis showing a note and three tumor volumes" width="100%">
</details>

<details>
<summary><b>📈 &nbsp;Model</b> &nbsp;— training curves and what the server is running</summary>
<br>
<img src="docs/images/model.png" alt="Model page with a training loss chart and details of the loaded model" width="100%">
</details>

## 🧠 How it works

```mermaid
flowchart LR
    A["📁 FLAIR · T1 · T1ce · T2"] --> B["⚖️ Normalize"]
    B --> C["🧊 224 mm brain cube"]
    C --> D["⬆️ Axial"]
    C --> E["➡️ Coronal"]
    C --> F["↗️ Sagittal"]
    D --> G(["🧠 RadImageNet ResNet50 U-Net"])
    E --> G
    F --> G
    G --> H["🤝 Average three views"]
    H --> I["🎯 Mask"]
    H --> J["📏 Measurements"]
    H --> K["🚦 Checks + 🔥 Grad-CAM++"]

    classDef input fill:#1e293b,stroke:#64748b,color:#fff
    classDef prep fill:#0f766e,stroke:#31caca,color:#fff
    classDef model fill:#2747d6,stroke:#8aa2ff,color:#fff,stroke-width:3px
    classDef out fill:#92400e,stroke:#efb13d,color:#fff
    class A input
    class B,C,D,E,F,H prep
    class G model
    class I,J,K out
```

| | Design choice | Why it matters |
| :-: | --- | --- |
| 🩻 | Encoder pretrained on **radiology images** | Starts from medical imaging, not everyday photos |
| 🔭 | **Three viewing planes**, one shared network | Each voxel is judged from three directions, and disagreement is measured |
| 🔄 | Training **tilts, shifts and scales the head in 3D** | Prepares for different patient positions |
| 🧱 | Training **simulates 2–8 mm thick slices** | 1,097 of 1,251 patients have at least one sequence that looks thick-sliced |
| 🧪 | **Patient-level split**, test set untouched | No patient appears in both training and testing |

## 📊 Where the model stands

> [!NOTE]
> **Early checkpoint: 2 of 30 epochs.** These are scores on 64 **validation** patients, which also pick the
> checkpoint. The 188 held-out test patients have **not been scored yet**.

| Tumor region | Validation Dice | |
| --- | :-: | --- |
| 🔵 Whole tumor | **0.908** | `██████████████████░░` |
| 🩵 Tumor core | **0.811** | `████████████████░░░░` |
| 🟡 Enhancing tumor | **0.799** | `████████████████░░░░` |

<div align="center">

| 👥 Patients | 🗃️ Scans and masks | 🏋️ Train / 🔧 Validate / 🧪 Test | ⚙️ Parameters |
| :-: | :-: | :-: | :-: |
| **1,251** | **6,255** | **875 / 188 / 188** | **28.1 M** |

</div>

### 🗺️ Roadmap

- [x] Data audit and acquisition calibration
- [x] Three-plane model, augmentation and training pipeline
- [x] Web app with history, input checks and explanations
- [ ] Finish the 30-epoch training run
- [ ] Score the held-out test patients
- [ ] Evaluate on hospitals the model has never seen
- [ ] External and clinical validation

## 🚀 Quick start

**Already set up with a trained model?** One command:

```powershell
python run.py
```

Then open **<http://127.0.0.1:8000/>** 🎉

<details>
<summary><b>🧰 &nbsp;First-time setup</b></summary>
<br>

**You need:** Python 3.11 with a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/), Node.js 20.19+
or 22.12+, and about 40 GB for the training cache besides the dataset. Developed on Windows 11 with an RTX 4060
Laptop GPU (8 GB). Training needs a CUDA GPU; analysis also runs, more slowly, on a CPU.

**1. Environment**

```powershell
conda create -n torch-gpu python=3.11
conda activate torch-gpu
# Install CUDA-enabled torch and torchvision from pytorch.org first, then:
python -m pip install -r requirements.txt
python -m ipykernel install --user --name torch-gpu --display-name torch-gpu
```

**2. Data.** Download the labeled BraTS 2021 Task 1 training cases into `data/raw/brats2021/<case>/`, then build
the manifest with the project's fixed split, stored in the git history:

```powershell
$assignments = Join-Path $env:TEMP 'neurovision-brats2021-assignments.json'
git show 2bf995f:data/splits.json | Set-Content -LiteralPath $assignments -Encoding utf8
python -m src.data.build_brats_index --assignments $assignments
```

**3. Encoder weights.** The trainer verifies the file's SHA-256.

```powershell
New-Item -ItemType Directory -Force artifacts/pretrained | Out-Null
curl.exe --fail --location "https://huggingface.co/Lab-Rasool/RadImageNet/resolve/1c94f2700886f822c953989255e039352fba6c56/ResNet50.pt" --output artifacts/pretrained/radimagenet-resnet50.pt
```

</details>

<details>
<summary><b>🏋️ &nbsp;Train the model</b></summary>
<br>

Run the notebooks in order with the **torch-gpu** kernel.

| Step | Notebook | What happens |
| :-: | --- | --- |
| 1️⃣ | [Data exploration](notebooks/01_data_exploration.ipynb) | Audits the cohort and calibrates the input checks |
| 2️⃣ | [Training](notebooks/02_lesion_training.ipynb) | Builds the cache, trains with progress bars, evaluates held-out patients |
| 3️⃣ | [Inference](notebooks/03_lesion_inference.ipynb) | Tries the saved model and checks the API returns the same mask |

The model is saved as `results/radimagenet_lesion/best.pt`. Set `resume=True` to continue an interrupted run. On
Windows each data-loading worker reserves about 2.6 GB of virtual memory, so close heavy programs or use
`workers=1` if training stalls.

</details>

<details>
<summary><b>🛠️ &nbsp;Develop with live reload</b></summary>
<br>

```powershell
python run.py --dev      # open http://127.0.0.1:5173/
```

</details>

<details>
<summary><b>🔌 &nbsp;Call the API directly</b></summary>
<br>

```powershell
curl.exe -F "flair=@case_flair.nii.gz" -F "t1=@case_t1.nii.gz" -F "t1ce=@case_t1ce.nii.gz" -F "t2=@case_t2.nii.gz" http://127.0.0.1:8000/api/lesion/analyze
```

Interactive docs live at <http://127.0.0.1:8000/api/docs>. Full reference: [docs/api.md](docs/api.md).

</details>

> [!TIP]
> **Input must be prepared:** four co-registered, skull-stripped NIfTI volumes of 240 × 240 × 155 voxels at 1 mm
> (the BraTS grid), each under 40 MiB. Raw DICOM needs converting and preprocessing first.

## 📚 Go deeper

<table>
<tr>
<td align="center" width="25%"><a href="docs/dataset.md"><h3>🗃️<br>Dataset</h3></a>Cohort, split, quality and acquisition</td>
<td align="center" width="25%"><a href="docs/architecture.md"><h3>🏗️<br>Architecture</h3></a>Model, training, inference and checks</td>
<td align="center" width="25%"><a href="docs/codebase.md"><h3>🧭<br>Codebase</h3></a>Every folder and file</td>
<td align="center" width="25%"><a href="docs/api.md"><h3>🔌<br>Web app and API</h3></a>Endpoints, settings and security</td>
</tr>
</table>

## ⚠️ Know the limits

> [!IMPORTANT]
> **NeuroVision AI is research software. It is not a medical device and must not guide patient care.**

- It has learned only from **BraTS 2021 glioma studies**. It has not been tested on healthy scans, other diseases
  or data from outside that collection, and it **cannot rule out a tumor**.
- The split separates patients, **not hospitals**.
- Upside-down, front-back flipped or mirrored file headers are **not detected**.
- Grad-CAM++ is a rough explanation of one slice, not a tumor outline or a confidence score.
- The web server has **no sign-in or encryption**. Keep it on your own computer and use de-identified data.

<details>
<summary><b>📖 &nbsp;References</b></summary>
<br>

- Baid U. et al. *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic
  Classification.* [arXiv:2107.02314](https://arxiv.org/abs/2107.02314), 2021.
- Menze B.H. et al. *The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS).* IEEE Transactions on
  Medical Imaging, 2015.
- Bakas S. et al. *Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and
  radiomic features.* Scientific Data, 2017.
- Mei X. et al. *RadImageNet: An Open Radiologic Deep Learning Research Dataset for Effective Transfer
  Learning.* Radiology: Artificial Intelligence, 2022. [Repository](https://github.com/BMEII-AI/RadImageNet).
- Chattopadhay A. et al. *Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional
  Networks.* WACV, 2018.

</details>

---

<div align="center">

**Built with** PyTorch · FastAPI · React · [NiiVue](https://github.com/niivue/niivue) · [React Bits](https://reactbits.dev)

Code under the [MIT License](LICENSE). BraTS data and RadImageNet weights keep their own terms.

⭐ **If this helps your research, give the repository a star.**

<a href="#-the-pitch">⬆️ Back to top</a>

</div>
