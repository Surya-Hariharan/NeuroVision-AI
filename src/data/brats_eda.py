"""Read-only integrity checks for the BraTS data exploration notebook."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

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
