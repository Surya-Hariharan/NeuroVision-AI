"""Index BraTS NIfTI volumes by patient, anatomical plane, and mask position."""

import argparse
import csv
import gzip
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np


SEQUENCES = ("flair", "t1", "t1ce", "t2", "seg")
PARTITIONS = {"train": "train", "val": "validation", "test": "test"}
PLANES = {"axial": "IS", "coronal": "PA", "sagittal": "LR"}
THIRDS = {
    "IS": ("inferior", "middle", "superior"),
    "PA": ("posterior", "middle", "anterior"),
    "LR": ("left", "central", "right"),
}


def load_partitions(raw, assignments):
    original = json.loads(assignments.read_text(encoding="utf-8-sig"))
    if original.keys() != PARTITIONS.keys():
        raise ValueError("Expected train, val, and test patient lists")
    case_ids = [case for split in original.values() for case in split]
    folders = {path.name for path in raw.iterdir() if path.is_dir()}
    if len(set(case_ids)) != len(case_ids) or set(case_ids) != folders:
        raise ValueError("The partition must assign every raw patient exactly once")
    return {label: sorted(original[key]) for key, label in PARTITIONS.items()}


def inspect_case(raw, case):
    files = {name: raw / case / f"{case}_{name}.nii.gz" for name in SEQUENCES}
    images = {name: nib.load(path) for name, path in files.items()}
    reference = images["seg"]
    affine = reference.affine
    for name, image in images.items():
        if len(image.shape) != 3 or image.shape != reference.shape or not np.allclose(image.affine, affine):
            raise ValueError(f"{case}: {name} does not share the mask grid")
        qform, qcode = image.get_qform(coded=True)
        sform, scode = image.get_sform(coded=True)
        if not (qcode or scode) or (qcode and scode and not np.allclose(qform, sform)):
            raise ValueError(f"{case}: {name} has a missing or conflicting coded transform")

    linear = affine[:3, :3]
    # A plane index selects anatomical slices only on an axis-aligned grid.
    aligned = np.abs(linear) > 1e-5
    if not np.all(aligned.sum(axis=0) == 1) or not np.all(aligned.sum(axis=1) == 1):
        raise ValueError(f"{case}: oblique grid requires resampling before indexing")

    orientation = nib.aff2axcodes(affine)
    mask = np.asanyarray(reference.dataobj)
    coordinates = np.nonzero(mask)
    if not coordinates[0].size:
        raise ValueError(f"{case}: empty glioma mask")
    return files, reference, coordinates, mask[coordinates], orientation


def index_case(raw, case, partition, slice_writers):
    files, reference, coordinates, labels, orientation = inspect_case(raw, case)
    if not np.isin(labels, (1, 2, 4)).all():
        raise ValueError(f"{case}: unexpected mask label")
    spacing = np.linalg.norm(reference.affine[:3, :3], axis=0)
    centroid = np.array([axis.mean() for axis in coordinates])
    center_mm = nib.affines.apply_affine(reference.affine, centroid)
    case_row = {
        "patient_id": case, "partition": partition, "stored_orientation": "".join(orientation),
        **{name: path.relative_to(raw).as_posix() for name, path in files.items()},
        "whole_mask_mm3": round(labels.size * np.prod(spacing), 3),
        "enhancing_mask_mm3": round(np.count_nonzero(labels == 4) * np.prod(spacing), 3),
        **{f"centroid_ras_{axis}_mm": round(value, 3) for axis, value in zip("xyz", center_mm)},
    }
    for plane, pair in PLANES.items():
        axis = next(index for index, direction in enumerate(orientation) if direction in pair)
        length = reference.shape[axis]
        fraction = (centroid[axis] + 0.5) / length
        if orientation[axis] == pair[0]:
            fraction = 1 - fraction
        case_row[f"{plane}_centroid_third"] = THIRDS[pair][int(fraction * 3)]
        counts = np.bincount(coordinates[axis], minlength=length)
        pixel_area = np.prod(np.delete(spacing, axis))
        slice_writers[plane].writerows(
            (case, partition, axis, index, int(count), round(count * pixel_area, 3))
            for index, count in enumerate(counts)
        )
    return case_row


def build(raw, assignments, output):
    partitions = load_partitions(raw, assignments)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "index"
        staging.mkdir()
        for partition, cases in partitions.items():
            folder = staging / partition
            folder.mkdir()
            with ExitStack() as stack:
                writers = {}
                for plane in PLANES:
                    handle = stack.enter_context(gzip.open(folder / f"{plane}.csv.gz", "wt", encoding="utf-8", newline=""))
                    writer = csv.writer(handle)
                    writer.writerow(("patient_id", "partition", "stored_axis", "slice_index_zero_based", "mask_voxels", "mask_area_mm2"))
                    writers[plane] = writer
                for case in cases:
                    rows.append(index_case(raw, case, partition, writers))
            print(f"Indexed {len(cases)} {partition} patients", flush=True)

        train_volumes = [row["whole_mask_mm3"] for row in rows if row["partition"] == "train"]
        cuts = np.quantile(train_volumes, (0.25, 0.5, 0.75)).tolist()
        for row in rows:
            row["volume_quartile"] = 1 + sum(row["whole_mask_mm3"] > cut for cut in cuts)
        with (staging / "patients.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = {
            "raw_path_base": raw.as_posix(),
            "patient_counts": {partition: len(cases) for partition, cases in partitions.items()},
            "stored_orientations": dict(Counter(row["stored_orientation"] for row in rows)),
            "training_volume_quartile_cutoffs_mm3": cuts,
            "position_definition": "Mask centroid binned into thirds of the stored field of view in anatomical directions. These are geometric bins, not lobes or clinical labels.",
            "slice_definition": "Zero-based index along the stored voxel axis. Zero area means the reference mask does not intersect that slice.",
        }
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/brats2021"))
    parser.add_argument("--assignments", type=Path, required=True, help="JSON with train, val, and test patient lists")
    parser.add_argument("--output", type=Path, default=Path("artifacts/dataset_split"))
    args = parser.parse_args()
    build(args.raw, args.assignments, args.output)
