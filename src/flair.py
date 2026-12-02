"""Shared input contract for axial scoring of prepared BraTS-style FLAIR volumes."""

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F


VOLUME_SHAPE = (240, 240, 155)
AFFINE = np.array([[-1, 0, 0, 0], [0, -1, 0, 239], [0, 0, 1, 0], [0, 0, 0, 1]])
IMAGE_SIZE = 224
ENCODER_BATCH_SIZE = 32
MASK_AREA_MM2 = 576
PREPROCESSING = "brats2021-axial-flair-zscore-v1"


def prepare_flair(image: nib.Nifti1Image) -> torch.Tensor:
    if image.shape != VOLUME_SHAPE or not np.allclose(image.affine, AFFINE, atol=1e-4):
        raise ValueError("Expected a prepared BraTS-style 240 × 240 × 155 FLAIR volume on the supported LPS grid.")
    qform, qcode = image.get_qform(coded=True)
    sform, scode = image.get_sform(coded=True)
    if not (qcode or scode) or (qcode and scode and not np.allclose(qform, sform, atol=1e-4)):
        raise ValueError("The volume has missing or conflicting orientation metadata.")

    volume = image.get_fdata(dtype=np.float32)
    if not np.isfinite(volume).all():
        raise ValueError("The volume contains nonfinite voxel values.")
    foreground = volume != 0
    brain = volume[foreground]
    if not brain.size:
        raise ValueError("The volume has no usable MRI foreground.")
    deviation = brain.std(dtype=np.float64)
    if deviation < 1e-6:
        raise ValueError("The volume has no usable MRI foreground.")
    brain -= brain.mean(dtype=np.float64)
    brain /= deviation
    volume[foreground] = brain
    return torch.from_numpy(np.ascontiguousarray(volume.transpose(2, 1, 0)))


def axial_batches(volume: torch.Tensor, indices: torch.Tensor, batch_size: int):
    offsets = torch.arange(-1, 2, device=volume.device)
    for center in indices.split(batch_size):
        neighbors = (center[:, None] + offsets).clamp(0, volume.shape[0] - 1)
        stack = volume[neighbors]
        yield F.interpolate(stack, (IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
