"""Estimate how each MRI sequence was originally acquired, from the prepared 1 mm volume.

BraTS volumes are resampled to 1 mm, but a sequence acquired with thick slices, or in another
plane, stays blurred along its original slice direction. Directional sharpness measures that blur:
the mean absolute second difference inside the brain along each axis, divided by the sharpest axis.
`configs/acquisition_calibration.json` maps the ratio to an approximate slice thickness. The
calibration is built by `src.data.calibrate_acquisition` from simulated thick-slice versions of sharp
training scans, so the thickness is an estimate under that blur model, not scanner metadata.

Volumes use the model order (Z, Y, X) = (inferior-superior, anterior-posterior, left-right).
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


AXES = ("inferior_superior", "anterior_posterior", "left_right")
CALIBRATION_PATH = Path(__file__).resolve().parents[2] / "configs" / "acquisition_calibration.json"
CORE_MARGIN = 4


def brain_core(foreground, margin=CORE_MARGIN):
    """Erode the brain mask so skull-strip edges do not count as image detail."""
    inverse = (~foreground).float()[None, None]
    grown = F.max_pool3d(inverse, 2 * margin + 1, stride=1, padding=margin)[0, 0]
    return grown == 0


def directional_sharpness(volume, core):
    """Sharpness along (Z, Y, X) for one (Z, Y, X) volume, relative to its sharpest axis."""
    volume = volume.float()
    energy = []
    for axis in range(3):
        second = volume.diff(n=2, dim=axis).abs()
        inner = core.narrow(axis, 1, core.shape[axis] - 2)
        energy.append(second[inner].mean() if inner.any() else torch.tensor(0.0))
    energy = torch.stack(energy)
    return (energy / energy.max().clamp(min=1e-12)).cpu().numpy()


def simulate_thickness(volume, axis, thickness, foreground=None):
    """Average over `thickness` mm along `axis` and resample back to 1 mm, keeping the brain mask.

    `volume` is (..., Z, Y, X) and `axis` is 0, 1 or 2 within the last three dimensions.
    """
    if thickness <= 1:
        return volume
    if foreground is None:
        foreground = volume != 0
    dim = volume.dim() - 3 + axis
    moved = volume.movedim(dim, -1)
    shape = moved.shape
    flat = moved.reshape(-1, 1, shape[-1]).float()
    low = F.interpolate(flat, size=max(2, round(shape[-1] / thickness)), mode="area")
    high = F.interpolate(low, size=shape[-1], mode="linear", align_corners=False)
    blurred = high.reshape(shape).movedim(-1, dim).to(volume.dtype)
    return torch.where(foreground, blurred, torch.zeros_like(blurred))


def load_calibration(path=CALIBRATION_PATH):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def estimate_thickness(ratio, axis, calibration):
    """Invert the calibrated median ratio-to-thickness curve for one axis."""
    curve = calibration["curves"][AXES[axis]]
    thickness = np.asarray(calibration["thickness_mm"], dtype=float)
    # np.interp needs a monotonic curve; guard against small upward steps in the fitted medians.
    ratios = np.minimum.accumulate(np.asarray(curve, dtype=float))
    # The median ratio falls as thickness grows; np.interp needs increasing x.
    return float(np.interp(ratio, ratios[::-1], thickness[::-1]))


def acquisition_profile(volumes, calibration=None):
    """Per-sequence blurriest axis, sharpness ratio and estimated thickness for a (C, Z, Y, X) study."""
    foreground = volumes.ne(0).any(0)
    core = brain_core(foreground)
    profiles = []
    for volume in volumes:
        sharpness = directional_sharpness(volume, core)
        axis = int(sharpness.argmin())
        ratio = float(sharpness[axis])
        profile = {"axis": AXES[axis], "ratio": round(ratio, 4),
                   "sharpness": [round(float(value), 4) for value in sharpness]}
        if calibration:
            thickness = estimate_thickness(ratio, axis, calibration)
            profile["thickness_mm"] = round(thickness, 2)
            profile["thick"] = thickness >= calibration["thick_threshold_mm"]
            # Blurrier than the thickest simulated scan: the estimate above is only a lower bound.
            profile["beyond_calibration"] = ratio < calibration["curves"][AXES[axis]][-1]
        profiles.append(profile)
    return profiles


def acquisition_group(profile):
    """A reporting label such as 'sharp' or 'thick_anterior_posterior'."""
    return f"thick_{profile['axis']}" if profile.get("thick") else "sharp"
