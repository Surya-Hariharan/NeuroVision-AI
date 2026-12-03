"""Cache preprocessed BraTS studies so training reads single slices instead of whole volumes.

Each case stores the tight brain bounding box of the normalized sequences as float16
(Z, 4, H, W), so one three-slice stack is contiguous on disk, plus its uint8 labels.
Preprocessing is the same `prepare_study` used at serving.

The default location is outside the repository so a synced folder does not upload it.
"""

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from tqdm.auto import tqdm

from src.lesion import (CROP_SHAPE, PREPROCESSING, SEQUENCES, crop_origin, prepare_labels,
                        prepare_study)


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
        occupied = foreground.any(dim=tuple(i for i in (2, 1, 0) if i != axis)).nonzero().flatten()
        box.append((int(occupied[0]), int(occupied[-1]) + 1))
    origin = crop_origin(volumes)
    for axis, (start, size) in enumerate(zip(origin, CROP_SHAPE), 1):
        if box[axis][0] < start or box[axis][1] > start + size:
            raise ValueError(f"{row['patient_id']}: brain exceeds the {CROP_SHAPE} crop")
    index = tuple(slice(*bounds) for bounds in box)
    images = volumes[(slice(None), *index)].permute(1, 0, 2, 3).numpy().astype(np.float16)
    target = labels[index].numpy()
    if int(np.count_nonzero(target)) != int(labels.count_nonzero()):
        raise ValueError(f"{row['patient_id']}: label voxels outside the brain bounding box")
    for suffix, array in (("image", images), ("label", target)):
        temporary = folder / f"{row['patient_id']}_{suffix}.tmp"
        with temporary.open("wb") as stream:
            np.save(stream, np.ascontiguousarray(array))
        temporary.replace(folder / f"{row['patient_id']}_{suffix}.npy")
    tumor = labels.flatten(1).any(1)
    brain = foreground.flatten(1).any(1)
    clipped = {}
    enhancing = labels == 3
    if enhancing.any():
        for position, name in enumerate(SEQUENCES):
            values = volumes[position]
            clipped[name] = float((values[enhancing] >= values.max() - 1e-6).float().mean())
    meta = {"preprocessing": PREPROCESSING, "box": box, "origin": origin,
            "tumor_slices": tumor.nonzero().flatten().tolist(),
            "other_slices": (brain & ~tumor).nonzero().flatten().tolist(),
            "enhancing_clipped_fraction": clipped}
    (folder / f"{row['patient_id']}.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def read_meta(folder, patient_id):
    path = Path(folder) / f"{patient_id}.json"
    if not path.is_file():
        return None
    meta = json.loads(path.read_text(encoding="utf-8"))
    return meta if meta.get("preprocessing") == PREPROCESSING else None


def read_stack(folder, patient_id, meta, center):
    """One cropped (12, H, W) input and (H, W) label, matching `slice_batch` on the crop."""
    images = np.load(Path(folder) / f"{patient_id}_image.npy", mmap_mode="r")
    labels = np.load(Path(folder) / f"{patient_id}_label.npy", mmap_mode="r")
    (z0, z1), (y0, y1), (x0, x1) = meta["box"]
    top, left = y0 - meta["origin"][0], x0 - meta["origin"][1]
    stack = np.zeros((3, 4, *CROP_SHAPE), dtype=np.float32)
    target = np.zeros(CROP_SHAPE, dtype=np.uint8)
    for position, z in enumerate((center - 1, center, center + 1)):
        z = min(max(z, 0), 154)
        if z0 <= z < z1:
            stack[position, :, top:top + y1 - y0, left:left + x1 - x0] = images[z - z0]
    if z0 <= center < z1:
        target[top:top + y1 - y0, left:left + x1 - x0] = labels[center - z0]
    # (slice, sequence) to the model's sequence-major channel order.
    return torch.from_numpy(stack.transpose(1, 0, 2, 3).reshape(12, *CROP_SHAPE).copy()), torch.from_numpy(target)


def read_case(folder, patient_id):
    """Rebuild full-grid volumes and labels from the cache."""
    meta = read_meta(folder, patient_id)
    images = np.load(Path(folder) / f"{patient_id}_image.npy")
    labels = np.load(Path(folder) / f"{patient_id}_label.npy")
    index = tuple(slice(*bounds) for bounds in meta["box"])
    volumes = torch.zeros(4, 155, 240, 240)
    volumes[(slice(None), *index)] = torch.from_numpy(images.astype(np.float32)).permute(1, 0, 2, 3)
    target = torch.zeros(155, 240, 240, dtype=torch.uint8)
    target[index] = torch.from_numpy(labels)
    return volumes, target


def build(raw, rows, folder, workers=6):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pending = [row for row in rows if read_meta(folder, row["patient_id"]) is None]
    print(f"Cache {folder} | {len(rows) - len(pending)} ready | {len(pending)} to build", flush=True)
    if pending:
        with ThreadPoolExecutor(workers) as pool:
            list(tqdm(pool.map(lambda row: cache_case(raw, row, folder), pending),
                      total=len(pending), desc="Caching studies", unit="study", mininterval=5))
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="artifacts/dataset_split/patients.csv")
    parser.add_argument("--raw", default="data/raw/brats2021")
    parser.add_argument("--cache", default=str(default_cache()))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with open(args.manifest, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    folder = build(args.raw, rows, args.cache, args.workers)
    metas = [read_meta(folder, row["patient_id"]) for row in rows]
    size = sum(path.stat().st_size for path in folder.iterdir()) / 1e9
    print(f"{len(metas)} studies cached, {size:.1f} GB")
    for name in SEQUENCES:
        values = [meta["enhancing_clipped_fraction"][name] for meta in metas if meta["enhancing_clipped_fraction"]]
        print(f"Enhancing tumor at the {name} upper clip: mean {np.mean(values):.4f}, "
              f"cases above 10%: {sum(value > 0.10 for value in values)}")


if __name__ == "__main__":
    main()
