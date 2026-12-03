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
UPPER_PERCENTILE = 99.95
# Intensity preprocessing, shared by the slice cache and serving.
INTENSITY = "brats2021-4seq-zscore-p9995-v3"
# Geometry: a 224 mm cube centered on the brain, at native 1 mm, viewed as axial, coronal or sagittal
# 224 x 224 slices. Every BraTS 2021 brain fits (largest extents 177 x 208 x 155 mm).
CUBE = 224
PLANES = ("axial", "coronal", "sagittal")
PREPROCESSING = f"{INTENSITY}-cube{CUBE}-planes-v4"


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


def cube_origin(foreground):
    """Corner of the cube in (Z, Y, X) voxels, centered on the brain bounding box. May be negative."""
    origin = []
    for axis in range(3):
        occupied = foreground.any(dim=tuple(a for a in range(3) if a != axis)).nonzero().flatten()
        length = foreground.shape[axis]
        center = (int(occupied[0]) + int(occupied[-1]) + 1) // 2 if len(occupied) else length // 2
        origin.append(center - CUBE // 2)
    return tuple(origin)


def _overlap(origin, shape):
    source, target = [], []
    for start, length in zip(origin, shape):
        low, high = max(start, 0), min(start + CUBE, length)
        source.append(slice(low, high))
        target.append(slice(low - start, high - start))
    return tuple(source), tuple(target)


def to_cube(array, origin):
    """(..., Z, Y, X) tensor to a zero-padded (..., CUBE, CUBE, CUBE) cube."""
    cube = array.new_zeros((*array.shape[:-3], CUBE, CUBE, CUBE))
    source, target = _overlap(origin, array.shape[-3:])
    cube[(..., *target)] = array[(..., *source)]
    return cube


def from_cube(cube, origin, shape):
    """Inverse of `to_cube` for a (..., CUBE, CUBE, CUBE) tensor and a (Z, Y, X) shape."""
    array = cube.new_zeros((*cube.shape[:-3], *shape))
    source, target = _overlap(origin, shape)
    array[(..., *source)] = cube[(..., *target)]
    return array


def plane_view(cube, plane):
    """(C, Z, Y, X) cube as (C, slices, rows, columns) for one viewing plane."""
    return {"axial": cube, "coronal": cube.permute(0, 2, 1, 3), "sagittal": cube.permute(0, 3, 1, 2)}[plane]


def plane_unview(view, plane):
    """Inverse of `plane_view`."""
    return {"axial": view, "coronal": view.permute(0, 2, 1, 3), "sagittal": view.permute(0, 2, 3, 1)}[plane]


def slice_batch(volumes, centers):
    """Stack each center slice with its two neighbors: (4, S, H, W) to (N, 12, H, W)."""
    offsets = torch.arange(-1, 2, device=volumes.device)
    indices = (torch.as_tensor(centers, device=volumes.device)[:, None] + offsets).clamp(0, volumes.shape[1] - 1)
    return volumes[:, indices].permute(1, 0, 2, 3, 4).flatten(1, 2)


def remove_small_enhancement(mask, min_voxels):
    """Relabel an implausibly small enhancing region as nonenhancing core."""
    enhancing = mask == 3
    if 0 < enhancing.sum() < min_voxels:
        mask[enhancing] = 1
    return mask


@torch.inference_mode()
def predict_study(model, volumes, device, planes=("axial",), batch_size=16, et_min_voxels=0):
    """Segment a (4, Z, Y, X) study. Probabilities from each plane are averaged.

    Returns the (Z, Y, X) label mask and details. With several planes, `plane_disagreement` is
    1 - |intersection| / |union| of the whole-tumor masks predicted from each plane alone.
    """
    foreground = volumes.ne(0).any(0)
    origin = cube_origin(foreground)
    cube = to_cube(volumes, origin).to(device)
    brain = cube.ne(0).any(0)
    total = torch.zeros((4, CUBE, CUBE, CUBE), device=device)
    plane_tumor = []
    for plane in planes:
        view = plane_view(cube, plane)
        occupied = plane_view(brain[None], plane)[0].flatten(1).any(1).nonzero().flatten().tolist()
        probability = torch.zeros((4, CUBE, CUBE, CUBE), device=device)
        probability[0] = 1
        for start in range(0, len(occupied), batch_size):
            chunk = occupied[start:start + batch_size]
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(slice_batch(view, chunk))
            probability[:, chunk] = logits.float().softmax(1).permute(1, 0, 2, 3)
        probability = plane_unview(probability, plane)
        total += probability
        if len(planes) > 1:
            plane_tumor.append(probability.argmax(0).ne(0) & brain)
    labels = total.argmax(0).to(torch.uint8)
    labels[~brain] = 0
    mask = from_cube(labels.cpu(), origin, tuple(foreground.shape)).numpy()
    details = {"planes": list(planes), "plane_disagreement": None}
    if plane_tumor:
        union = torch.stack(plane_tumor).any(0).sum()
        intersection = torch.stack(plane_tumor).all(0).sum()
        details["plane_disagreement"] = float(1 - intersection / union) if union else 0.0
    return remove_small_enhancement(mask, et_min_voxels), details


def orientation_metrics(foreground):
    """Anatomical plausibility of a canonical (Z, Y, X) brain mask. Used to catch wrong headers."""
    extents, centers = [], []
    for axis in range(3):
        profile = foreground.sum(dim=tuple(a for a in range(3) if a != axis)).double()
        occupied = profile.nonzero().flatten()
        low, high = int(occupied[0]), int(occupied[-1])
        extents.append(high - low + 1)
        mass = float((profile * torch.arange(len(profile), dtype=torch.float64)).sum() / profile.sum())
        centers.append(mass - (low + high) / 2)
    return {
        # The head is longer front to back than left to right.
        "anterior_posterior_longest": bool(extents[1] > extents[2]),
        # Brain mass sits above the middle of its head-foot extent (the brainstem tapers below).
        "superior_mass": bool(centers[0] > 0),
        "touches_in_plane_border": bool(foreground[:, [0, -1], :].any() or foreground[:, :, [0, -1]].any()),
        "brain_ml": float(foreground.sum()) / 1000,
    }


def input_checks(volumes, calibration):
    """Warnings for studies unlike the training data. Each check was validated by calibration."""
    from src.data.acquisition import acquisition_profile

    checks = []
    if calibration is None:
        return checks, None
    foreground = volumes.ne(0).any(0)
    metrics = orientation_metrics(foreground)
    messages = {"anterior_posterior_longest": "Brain is wider left to right than front to back. "
                                              "The header orientation may be wrong.",
                "superior_mass": "Brain appears upside down in the head-foot direction. "
                                 "The header orientation may be wrong."}
    for rule, settings in calibration["orientation_rules"].items():
        if settings["enabled"]:
            checks.append({"check": rule, "status": "ok" if metrics[rule] else "warning",
                           "detail": "Consistent with training studies." if metrics[rule] else messages[rule]})
    low, high = calibration["brain_ml_range"]
    plausible = 0.9 * low <= metrics["brain_ml"] <= 1.1 * high and not metrics["touches_in_plane_border"]
    checks.append({"check": "skull_stripped", "status": "ok" if plausible else "warning",
                   "detail": f"Foreground {metrics['brain_ml']:.0f} mL (training {low:.0f}-{high:.0f} mL)."
                   + ("" if plausible else " The study may not be skull-stripped or cropped like BraTS.")})
    profiles = acquisition_profile(volumes, calibration)
    for name, profile in zip(SEQUENCES, profiles):
        limit = calibration["training_max_thickness_mm"][name]
        beyond = profile["beyond_calibration"]
        outside = beyond or profile["thickness_mm"] > limit
        plane = profile["axis"].replace("_", "-")
        checks.append({"check": f"{name}_acquisition", "status": "warning" if outside else "ok",
                       "detail": (f"Blurriest along {plane}, about {profile['thickness_mm']:.1f} mm slices."
                                  + (" Blurrier than the calibrated range." if beyond else
                                     f" Thicker than 99% of training ({limit:.1f} mm)." if outside else ""))})
    return checks, profiles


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
    origin = cube_origin(volumes.ne(0).any(0))
    level = center - origin[0]
    cube_mask = to_cube(torch.from_numpy(np.ascontiguousarray(mask))[None], origin)[0, level]
    area = torch.isin(cube_mask, torch.tensor(REGIONS[region], dtype=cube_mask.dtype)).to(device)
    if not area.any():
        return None
    inputs = slice_batch(to_cube(volumes, origin), [level]).to(device)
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
    activation = activation * inputs[0, 1::3].ne(0).any(0)
    maximum = activation.max()
    if not torch.isfinite(maximum) or maximum <= 0:
        return None
    layer = torch.zeros((CUBE, CUBE, CUBE))
    layer[level] = (activation / maximum).detach().cpu()
    return from_cube(layer, origin, tuple(mask.shape))[center].numpy()
