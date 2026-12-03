"""Cache preprocessed BraTS studies so training reads compact brain boxes instead of NIfTI files.

Each patient gets three files in the cache folder:
  <id>_image.npy  float16 (Z, 4, Y, X), the normalized sequences inside the brain bounding box
  <id>_label.npy  uint8 (Z, Y, X), labels 0-3 inside the same box
  <id>.json       the box, the cube origin, and per viewing plane the cube slices with tumor or other brain
Intensity preprocessing is the same `prepare_study` used by the web app.

The default folder is outside the repository (about 37 GB) so a synced folder does not upload it.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from tqdm.auto import tqdm

from src.lesion import CUBE, INTENSITY, SEQUENCES, cube_origin, prepare_labels, prepare_study


PLANE_AXIS = {"axial": 0, "coronal": 1, "sagittal": 2}


def default_cache():
    configured = os.getenv("LESION_CACHE")
    if configured:
        return Path(configured)
    base = Path(os.getenv("LOCALAPPDATA") or Path.home() / ".cache")
    return base / "neurovision" / "lesion-cache"


def load_raw_case(raw, row):
    """Full-grid (4, Z, Y, X) volumes and (Z, Y, X) labels straight from NIfTI."""
    images = {key: nib.load(Path(raw) / row[key]) for key in SEQUENCES}
    volumes, reference = prepare_study(images)
    labels = prepare_labels(nib.load(Path(raw) / row["seg"]), reference)
    return volumes, labels


def cache_case(raw, row, folder):
    volumes, labels = load_raw_case(raw, row)
    foreground = volumes.ne(0).any(0)
    box = []
    for axis in range(3):
        occupied = foreground.any(dim=tuple(i for i in range(3) if i != axis)).nonzero().flatten()
        box.append([int(occupied[0]), int(occupied[-1]) + 1])
    index = tuple(slice(*bounds) for bounds in box)
    target = labels[index].numpy()
    if int(np.count_nonzero(target)) != int(labels.count_nonzero()):
        raise ValueError(f"{row['patient_id']}: label voxels outside the brain bounding box")
    origin = cube_origin(foreground)
    planes = {}
    for plane, axis in PLANE_AXIS.items():
        others = tuple(a for a in range(3) if a != axis)
        offset = box[axis][0] - origin[axis]
        tumor = np.flatnonzero(target.any(axis=others)) + offset
        brain = np.flatnonzero(foreground[index].numpy().any(axis=others)) + offset
        if brain.min() < 0 or brain.max() >= CUBE:
            raise ValueError(f"{row['patient_id']}: brain exceeds the {CUBE} mm cube")
        planes[plane] = {"tumor": tumor.tolist(), "other": np.setdiff1d(brain, tumor).tolist()}
    images = volumes[(slice(None), *index)].permute(1, 0, 2, 3).numpy().astype(np.float16)
    np.save(folder / f"{row['patient_id']}_image.npy", np.ascontiguousarray(images))
    np.save(folder / f"{row['patient_id']}_label.npy", np.ascontiguousarray(target))
    meta = {"preprocessing": INTENSITY, "box": box, "cube_origin": list(origin), "planes": planes}
    # Written last, so a case only counts as cached once all its files exist.
    (folder / f"{row['patient_id']}.json").write_text(json.dumps(meta), encoding="utf-8")


def read_meta(folder, patient_id):
    path = Path(folder) / f"{patient_id}.json"
    if not path.is_file():
        return None
    meta = json.loads(path.read_text(encoding="utf-8"))
    return meta if meta.get("preprocessing") == INTENSITY and "planes" in meta else None


def read_box(folder, patient_id):
    """Cached (Z, 4, Y, X) float16 image box and (Z, Y, X) uint8 label box."""
    return (np.load(Path(folder) / f"{patient_id}_image.npy"),
            np.load(Path(folder) / f"{patient_id}_label.npy"))


def read_case(folder, patient_id):
    """Rebuild full-grid volumes and labels from the cache."""
    meta = read_meta(folder, patient_id)
    images, labels = read_box(folder, patient_id)
    index = tuple(slice(*bounds) for bounds in meta["box"])
    volumes = torch.zeros(4, 155, 240, 240)
    volumes[(slice(None), *index)] = torch.from_numpy(images.astype(np.float32)).permute(1, 0, 2, 3)
    target = torch.zeros(155, 240, 240, dtype=torch.uint8)
    target[index] = torch.from_numpy(labels)
    return volumes, target


def build(raw, rows, folder, workers=6):
    """Cache every listed patient that is missing or out of date. Returns the cache folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pending = [row for row in rows if read_meta(folder, row["patient_id"]) is None]
    print(f"Cache {folder}: {len(rows) - len(pending)} ready, {len(pending)} to build")
    if pending:
        with ThreadPoolExecutor(workers) as pool:
            list(tqdm(pool.map(lambda row: cache_case(raw, row, folder), pending), total=len(pending),
                      desc="Caching studies", unit="study"))
    return folder
