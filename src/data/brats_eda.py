"""Read-only integrity checks for the BraTS data exploration notebook."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.data.build_brats_index import SEQUENCES
from src.flair import AFFINE, VOLUME_SHAPE


def audit_volumes(raw: Path, patients: pd.DataFrame) -> pd.DataFrame:
    """Audit every header and check exact file duplication within each sequence."""
    expected = set(patients.patient_id)
    folders = {folder.name for folder in raw.iterdir() if folder.is_dir()}
    if not patients.patient_id.is_unique or expected != folders:
        raise ValueError("The patient manifest must match the raw folders exactly with one row per case.")

    def audit_case(patient):
        rows = []
        for sequence in SEQUENCES:
            filename = f"{patient.patient_id}_{sequence}.nii.gz"
            relative_path = Path(patient.patient_id, filename)
            if Path(getattr(patient, sequence)) != relative_path:
                raise ValueError(f"Unexpected {sequence} path for {patient.patient_id}.")
            path = raw / relative_path
            image = nib.load(path)
            qform, qcode = image.get_qform(coded=True)
            sform, scode = image.get_sform(coded=True)
            if not (qcode or scode) or (qcode and scode and not np.allclose(qform, sform, atol=1e-4)):
                raise ValueError(f"Missing or conflicting coded transforms: {path.name}")
            if image.shape != VOLUME_SHAPE or not np.allclose(image.affine, AFFINE, atol=1e-4):
                raise ValueError(f"Volume outside the prepared BraTS grid: {path.name}")
            with path.open("rb") as stream:
                fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
            row = {
                "patient_id": patient.patient_id,
                "partition": patient.partition,
                "sequence": sequence,
                "shape": image.shape,
                "spacing_mm": tuple(float(value) for value in nib.affines.voxel_sizes(image.affine)),
                "orientation": "".join(nib.aff2axcodes(image.affine)),
                "dtype": image.get_data_dtype().name,
                "qform_only": not bool(scode),
                "sha256": fingerprint,
            }
            if sequence == "seg":
                mask = np.asarray(image.dataobj)
                counts = {f"label_{label}_voxels": int(np.count_nonzero(mask == label)) for label in (1, 2, 4)}
                whole = sum(counts.values())
                if whole != np.count_nonzero(mask) or not whole:
                    raise ValueError(f"Unexpected label or empty mask: {path.name}")
                if whole != patient.whole_mask_mm3 or counts["label_4_voxels"] != patient.enhancing_mask_mm3:
                    raise ValueError(f"Mask volume disagrees with the patient manifest: {path.name}")
                row.update(counts)
            rows.append(row)
        return rows

    with ThreadPoolExecutor(max_workers=6) as pool:
        cases = pool.map(audit_case, patients.itertuples(index=False))
        return pd.DataFrame(row for case in cases for row in case)


def load_plane_indexes(index: Path, patients: pd.DataFrame) -> pd.DataFrame:
    """Check every indexed slice and reconstruct each mask volume in all three planes."""
    blocks = []
    for partition in ("train", "validation", "test"):
        expected = patients.loc[patients.partition.eq(partition)].set_index("patient_id")
        for plane, axis in (("axial", 2), ("coronal", 1), ("sagittal", 0)):
            slices = pd.read_csv(index / partition / f"{plane}.csv.gz")
            keys = ["patient_id", "slice_index_zero_based"]
            if (
                not slices.partition.eq(partition).all()
                or not slices.stored_axis.eq(axis).all()
                or set(slices.patient_id) != set(expected.index)
                or slices.duplicated(keys).any()
                or not slices.slice_index_zero_based.between(0, VOLUME_SHAPE[axis] - 1).all()
                or not slices.groupby("patient_id").size().eq(VOLUME_SHAPE[axis]).all()
                or not slices.mask_area_mm2.ge(0).all()
                or not slices.mask_area_mm2.eq(slices.mask_voxels).all()
            ):
                raise ValueError(f"Invalid slice index: {partition}/{plane}.")
            reconstructed = slices.groupby("patient_id").mask_area_mm2.sum().reindex(expected.index)
            if not np.allclose(reconstructed, expected.whole_mask_mm3):
                raise ValueError(f"Mask volume mismatch: {partition}/{plane}.")
            blocks.append(slices.assign(plane=plane))
    return pd.concat(blocks, ignore_index=True)


MASK_MISMATCH_LIMIT = 0.01
WEAK_ENHANCEMENT_GAIN = 0.2
WEAK_FLAIR_CONTRAST = 0.3


def audit_cases(raw: Path, patients: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    """Voxel-level quality flags and reporting groups per patient. Never used as model inputs."""

    def audit_case(patient):
        volumes = {name: np.asarray(nib.load(raw / getattr(patient, name)).dataobj, dtype=np.float32)
                   for name in ("flair", "t1", "t1ce", "t2")}
        image = nib.load(raw / patient.seg)
        mask = np.asarray(image.dataobj).astype(np.uint8)
        whole, enhancing = mask > 0, mask == 4
        brain = volumes["flair"] != 0
        mismatch = max(float((brain ^ (volumes[name] != 0)).sum() / brain.sum()) for name in ("t1", "t1ce", "t2"))

        def standardized(name):
            values = volumes[name]
            foreground = values[values != 0]
            return (values - foreground.mean()) / foreground.std()

        reference = brain & ~whole
        flair = standardized("flair")
        contrast = float(flair[whole].mean() - flair[reference].mean())
        gain = np.nan
        if enhancing.sum() > 50:
            t1, t1ce = standardized("t1"), standardized("t1ce")
            gain = float((t1ce[enhancing].mean() - t1ce[reference].mean())
                         - (t1[enhancing].mean() - t1[reference].mean()))
        # Stored LPS grid: the first voxel index increases toward the patient's left.
        occupied = np.flatnonzero(brain.any(axis=(1, 2)))
        left = float((np.nonzero(whole)[0] > (occupied[0] + occupied[-1]) / 2).mean())
        flags = [name for name, active in (
            ("mask_mismatch", mismatch > MASK_MISMATCH_LIMIT),
            ("weak_enhancement_on_t1ce", gain < WEAK_ENHANCEMENT_GAIN),
            ("weak_flair_contrast", contrast < WEAK_FLAIR_CONTRAST),
        ) if active]
        return {
            "patient_id": patient.patient_id, "partition": patient.partition,
            "file_type": nib.load(raw / patient.flair).get_data_dtype().name,
            "whole_ml": whole.sum() / 1000, "core_ml": np.isin(mask, (1, 4)).sum() / 1000,
            "enhancing_ml": enhancing.sum() / 1000,
            "side": "left" if left > 0.9 else "right" if left < 0.1 else "crosses_midline",
            "mask_mismatch": "yes" if mismatch > MASK_MISMATCH_LIMIT else "no",
            "mask_mismatch_fraction": round(mismatch, 4), "flair_tumor_contrast": round(contrast, 3),
            "t1ce_enhancement_gain": round(gain, 3), "flags": ";".join(flags),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = pool.map(audit_case, patients.itertuples(index=False))
        return pd.DataFrame(tqdm(records, total=len(patients), desc="Auditing cases", unit="case"))
