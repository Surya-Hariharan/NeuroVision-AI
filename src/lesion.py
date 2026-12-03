"""Shared BraTS volume preprocessing, inference and physical measurements."""

import numpy as np
import torch
from nibabel import as_closest_canonical
from nibabel.affines import apply_affine
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform, apply_orientation
from torch.nn import functional as F


SEQUENCES = ("flair", "t1", "t1ce", "t2")
REGIONS = {"whole_tumor": (1, 2, 3), "tumor_core": (1, 3), "enhancing_tumor": (3,)}
BRATS_SHAPE = (240, 240, 155)
# Native 1 mm in-plane crop as (front-back, left-right). Every BraTS 2021 brain fits.
CROP_SHAPE = (224, 192)
UPPER_PERCENTILE = 99.95
PREPROCESSING = "brats2021-4seq-zscore-p9995-crop224x192-v3"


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
        normalized = (brain - brain.mean()) / brain.std()
        # Only the extreme upper tail is clipped: tumor signal on FLAIR and T1ce often exceeds 5 SD.
        values[foreground] = np.clip(normalized, -5, np.percentile(normalized, UPPER_PERCENTILE))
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


def crop_origin(volumes):
    """Top-left corner of the in-plane crop, centered on the brain of a (4, Z, Y, X) study."""
    plane = volumes.ne(0).any(0).any(0)
    origin = []
    for axis, size in enumerate(CROP_SHAPE):
        occupied = plane.any(1 - axis).nonzero().flatten()
        length = plane.shape[axis]
        center = (int(occupied[0]) + int(occupied[-1]) + 1) // 2 if len(occupied) else length // 2
        origin.append(min(max(center - size // 2, 0), length - size))
    return tuple(origin)


def crop_plane(array, origin):
    """Crop the last two axes of a tensor or array."""
    (top, left), (height, width) = origin, CROP_SHAPE
    return array[..., top:top + height, left:left + width]


def slice_batch(volumes, centers):
    """Stack each center slice with its two neighbors: (4, Z, H, W) to (N, 12, H, W)."""
    indices = (torch.as_tensor(centers)[:, None] + torch.arange(-1, 2)).clamp(0, volumes.shape[1] - 1)
    return volumes[:, indices].permute(1, 0, 2, 3, 4).flatten(1, 2)


def remove_small_enhancement(mask, min_voxels):
    """Relabel an implausibly small enhancing region as nonenhancing core."""
    enhancing = mask == 3
    if 0 < enhancing.sum() < min_voxels:
        mask[enhancing] = 1
    return mask


@torch.inference_mode()
def predict_mask(model, volumes, device, batch_size=8, et_min_voxels=0):
    origin = crop_origin(volumes)
    cropped = crop_plane(volumes, origin)
    mask = torch.zeros(volumes.shape[1:], dtype=torch.uint8)
    target = crop_plane(mask, origin)
    for start in range(0, volumes.shape[1], batch_size):
        stop = min(start + batch_size, volumes.shape[1])
        inputs = slice_batch(cropped, range(start, stop)).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(inputs)
        labels = logits.argmax(1).cpu().to(torch.uint8)
        labels[~cropped[:, start:stop].ne(0).any(0)] = 0
        target[start:stop] = labels
    return remove_small_enhancement(mask.numpy(), et_min_voxels)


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
    origin = crop_origin(volumes)
    area = torch.from_numpy(np.isin(crop_plane(mask[center], origin), REGIONS[region]).copy()).to(device)
    if not area.any():
        return None
    inputs = slice_batch(crop_plane(volumes, origin), [center]).to(device)
    logits, features = model(inputs, return_features=True)
    margin = logits[0, list(REGIONS[region])].logsumexp(0) - logits[0, 0]
    gradient = torch.autograd.grad(margin[area].mean(), features)[0]
    grad2 = gradient.square()
    denominator = 2 * grad2 + gradient.pow(3) * features.sum(dim=(-2, -1), keepdim=True)
    alpha = grad2 / torch.where(denominator.abs() > 1e-12, denominator, torch.ones_like(denominator))
    weights = (alpha * gradient.relu()).sum(dim=(-2, -1), keepdim=True)
    activation = (weights * features).sum(1, keepdim=True).relu()
    activation = F.interpolate(activation, size=area.shape, mode="bilinear", align_corners=False)[0, 0]
    # The map is shown on brain voxels only; upsampled values over empty background carry no anatomy.
    brain = inputs[0, 1::3].ne(0).any(0)
    activation = activation * brain
    maximum = activation.max()
    if not torch.isfinite(maximum) or maximum <= 0:
        return None
    heatmap = np.zeros(mask.shape[-2:], dtype=np.float32)
    crop_plane(heatmap, origin)[:] = (activation / maximum).detach().cpu().numpy()
    return heatmap
