"""Shared BraTS volume preprocessing, inference and physical measurements."""

import numpy as np
import torch
from nibabel import as_closest_canonical
from nibabel.affines import apply_affine
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform, apply_orientation
from torch.nn import functional as F


SEQUENCES = ("flair", "t1", "t1ce", "t2")
REGIONS = {"whole_tumor": (1, 2, 3), "tumor_core": (1, 3), "enhancing_tumor": (3,)}
IMAGE_SIZE = 192
BRATS_SHAPE = (240, 240, 155)


def validate_grid(image):
    if (sorted(image.shape) != sorted(BRATS_SHAPE) or image.affine is None
            or not np.isfinite(image.affine).all()
            or image.header.get_xyzt_units()[0] != "mm"):
        raise ValueError("Use co-registered, skull-stripped BraTS-style NIfTI volumes on a 1 mm grid.")
    canonical = as_closest_canonical(image)
    affine = canonical.affine
    if (canonical.shape != BRATS_SHAPE
            or not np.allclose(affine[:3, :3], np.eye(3), atol=1e-4)):
        raise ValueError("Use co-registered, skull-stripped BraTS-style NIfTI volumes on a 1 mm grid.")
    return canonical


def prepare_study(images):
    canonical = [validate_grid(images[sequence]) for sequence in SEQUENCES]
    if any(not np.allclose(canonical[0].affine, image.affine, atol=1e-4, rtol=0) for image in canonical):
        raise ValueError("All four MRI sequences must share the same physical grid.")
    volumes = []
    for image in canonical:
        values = image.get_fdata(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("MRI intensities must be finite.")
        foreground = values != 0
        brain = values[foreground]
        if not brain.size or brain.std() <= 1e-6:
            raise ValueError("Each MRI sequence must contain a nonconstant foreground.")
        values[foreground] = np.clip((brain - brain.mean()) / brain.std(), -5, 5)
        # NIfTI (X, Y, Z) to model (Z, Y, X).
        volumes.append(torch.from_numpy(values.transpose(2, 1, 0).copy()))
    return torch.stack(volumes), canonical[0]


def prepare_labels(image, reference):
    canonical = validate_grid(image)
    if not np.allclose(canonical.affine, reference.affine, atol=1e-4, rtol=0):
        raise ValueError("Segmentation and MRI grids differ.")
    labels = np.asarray(canonical.dataobj)
    if not np.isin(labels, (0, 1, 2, 4)).all():
        raise ValueError("Unexpected BraTS label.")
    labels = labels.transpose(2, 1, 0).astype(np.uint8)
    labels[labels == 4] = 3
    return torch.from_numpy(labels)


def slice_batch(volumes, centers):
    indices = (torch.as_tensor(centers)[:, None] + torch.arange(-1, 2)).clamp(0, volumes.shape[1] - 1)
    slices = volumes[:, indices].permute(1, 0, 2, 3, 4).flatten(1, 2)
    return F.interpolate(slices, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)


@torch.inference_mode()
def predict_mask(model, volumes, device, batch_size=8):
    batches = []
    for start in range(0, volumes.shape[1], batch_size):
        centers = range(start, min(start + batch_size, volumes.shape[1]))
        inputs = slice_batch(volumes, centers).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(inputs)
        logits = F.interpolate(logits.float(), size=volumes.shape[-2:], mode="bilinear", align_corners=False)
        labels = logits.argmax(1).cpu().to(torch.uint8)
        labels[~volumes[:, centers].ne(0).any(0)] = 0
        batches.append(labels)
    return torch.cat(batches).numpy()


def original_orientation(array, reference):
    transform = ornt_transform(axcodes2ornt(("R", "A", "S")), io_orientation(reference.affine))
    return apply_orientation(array.transpose(2, 1, 0), transform)


def measurements(mask, affine):
    results = {}
    voxel_ml = abs(np.linalg.det(affine[:3, :3])) / 1000
    voxel_extents = np.abs(affine[:3, :3]).sum(axis=1)
    for region, labels in REGIONS.items():
        voxels = np.argwhere(np.isin(mask, labels))
        extents = None
        if len(voxels):
            points = apply_affine(affine, voxels)
            extents = dict(zip(("left_right", "anterior_posterior", "inferior_superior"),
                               np.round(np.ptp(points, axis=0) + voxel_extents, 2).tolist()))
        results[region] = {"volume_ml": round(len(voxels) * voxel_ml, 3), "extent_mm": extents}
    return results


def lesion_gradcam(model, volumes, mask, center, device, region="whole_tumor"):
    """Explain a region's logit margin within the predicted area on one axial slice."""
    area = torch.from_numpy(np.isin(mask[center], REGIONS[region])).to(device)
    if not area.any():
        return None
    inputs = slice_batch(volumes, [center]).to(device)
    logits, features = model(inputs, return_features=True)
    logits = F.interpolate(logits, size=area.shape, mode="bilinear", align_corners=False)[0]
    margin = logits[list(REGIONS[region])].logsumexp(0) - logits[0]
    gradient = torch.autograd.grad(margin[area].mean(), features)[0]
    grad2 = gradient.square()
    denominator = 2 * grad2 + gradient.pow(3) * features.sum(dim=(-2, -1), keepdim=True)
    alpha = grad2 / torch.where(denominator.abs() > 1e-12, denominator, torch.ones_like(denominator))
    weights = (alpha * gradient.relu()).sum(dim=(-2, -1), keepdim=True)
    activation = (weights * features).sum(1, keepdim=True).relu()
    activation = F.interpolate(activation, size=area.shape, mode="bilinear", align_corners=False)[0, 0]
    maximum = activation.max()
    if not torch.isfinite(maximum) or maximum <= 0:
        return None
    return (activation / maximum).detach().cpu().numpy()
