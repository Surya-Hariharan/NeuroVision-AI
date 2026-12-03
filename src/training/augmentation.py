"""Build training slices from cached brain boxes through a random 3D transform, on the GPU.

Scans in BraTS differ in head position and in how each sequence was acquired (slice thickness
and plane). Each training draw therefore:
  1. simulates a thick-slice acquisition on some sequences,
  2. tilts, rolls, turns, scales, shifts and mirrors the whole head in 3D,
  3. samples the requested axial, coronal or sagittal slices (with their neighbors),
  4. adds a bias field, gamma change, noise, gain and offset.
Labels follow the same geometry (nearest neighbor) and are never blurred. With no transform the
output equals the slices used at inference.

Coordinates are (Z, Y, X) = (inferior-superior, anterior-posterior, left-right) in 1 mm voxels.
"""

import math

import torch
from torch.nn import functional as F

from src.data.acquisition import simulate_thickness
from src.lesion import CUBE, SEQUENCES


PLANE_WEIGHTS = {"axial": 0.5, "coronal": 0.25, "sagittal": 0.25}
ROTATION_DEG = 15          # about each axis
SHIFT_MM = 10              # along each axis
SCALE = (0.9, 1.1)
UNCHANGED_P = 0.2          # keep the geometry apart from the mirror
THICK_P = 0.5              # per sequence
THICKNESS_MM = (2.0, 8.0)          # covers about 99% of the scans measured in notebook 1
BIAS_P, GAMMA_P, NOISE_P = 0.5, 0.3, 0.3


def rotation(angles):
    """3x3 rotation in (Z, Y, X) coordinates for angles (radians) about the Z, Y and X axes."""
    (cz, sz), (cy, sy), (cx, sx) = [(math.cos(a), math.sin(a)) for a in angles]
    about_z = torch.tensor([[1, 0, 0], [0, cz, -sz], [0, sz, cz]], dtype=torch.float64)
    about_y = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float64)
    about_x = torch.tensor([[cx, -sx, 0], [sx, cx, 0], [0, 0, 1]], dtype=torch.float64)
    return about_z @ about_y @ about_x


def chance(generator):
    return float(torch.rand((), generator=generator))


def random_transform(generator):
    """Forward map p = A (q - center) + center + shift, returned as (A, shift)."""
    def uniform(low, high):
        return low + (high - low) * chance(generator)

    mirror = torch.diag(torch.tensor([1.0, 1.0, -1.0 if chance(generator) < 0.5 else 1.0], dtype=torch.float64))
    if chance(generator) < UNCHANGED_P:
        return mirror, torch.zeros(3, dtype=torch.float64)
    angles = [math.radians(uniform(-ROTATION_DEG, ROTATION_DEG)) for _ in range(3)]
    scale = uniform(*SCALE)
    shift = torch.tensor([uniform(-SHIFT_MM, SHIFT_MM) for _ in range(3)], dtype=torch.float64)
    return rotation(angles) * scale @ mirror, shift


def cube_points(plane, slices, device):
    """Cube (Z, Y, X) coordinates of every pixel of the given plane slices: (S, CUBE, CUBE, 3)."""
    index = torch.arange(CUBE, device=device, dtype=torch.float32)
    level = torch.as_tensor(slices, device=device, dtype=torch.float32)[:, None, None].expand(-1, CUBE, CUBE)
    rows = index[None, :, None].expand(len(slices), CUBE, CUBE)
    columns = index[None, None, :].expand(len(slices), CUBE, CUBE)
    order = {"axial": (level, rows, columns), "coronal": (rows, level, columns), "sagittal": (rows, columns, level)}
    return torch.stack(order[plane], dim=-1)


def sample_draw(image, labels, box_low, origin, plane, centers, transform, device):
    """Sample one draw from a cached (4, Z, Y, X) box and its (Z, Y, X) labels.

    Returns images (4, 3N, CUBE, CUBE) with three neighbors per center, labels (N, CUBE, CUBE),
    and the sampling grid.
    """
    matrix, shift = transform
    centers = torch.as_tensor(centers)
    slices = (centers[:, None] + torch.arange(-1, 2)).clamp(0, CUBE - 1).flatten()
    corner = torch.tensor(origin, device=device, dtype=torch.float32)
    points = cube_points(plane, slices.tolist(), device) + corner
    center = corner + CUBE // 2
    inverse = torch.linalg.inv(matrix).to(device=device, dtype=torch.float32)
    source = (points - center - shift.to(device=device, dtype=torch.float32)) @ inverse.T + center
    size = torch.tensor(image.shape[1:], device=device, dtype=torch.float32)
    local = source - torch.tensor(box_low, device=device, dtype=torch.float32)
    grid = (2 * local / (size - 1).clamp(min=1) - 1).flip(-1)[None]
    sampled = F.grid_sample(image[None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
    middle = grid.view(1, len(centers), 3, CUBE, CUBE, 3)[:, :, 1]
    target = F.grid_sample(labels[None, None].float(), middle, mode="nearest", padding_mode="zeros",
                           align_corners=True)[0, 0]
    return sampled, target.long(), grid


def thick_slices(image, generator):
    """Simulate a thick-slice acquisition along a random axis on some sequences."""
    foreground = image.ne(0).any(0)
    for channel in range(len(SEQUENCES)):
        if chance(generator) < THICK_P:
            axis = int(torch.randint(3, (), generator=generator))
            thickness = THICKNESS_MM[0] + (THICKNESS_MM[1] - THICKNESS_MM[0]) * chance(generator)
            image[channel] = simulate_thickness(image[channel], axis, thickness, foreground)
    return image


def scanner_effects(sampled, grid, generator):
    """Bias field, gamma, noise, gain and offset per sequence, on brain voxels only."""
    device = sampled.device
    # Values are z-scores; shifting them keeps multiplicative effects acting on positive intensities.
    shift = 3.0
    for channel in range(len(SEQUENCES)):
        values, inside = sampled[channel], sampled[channel] != 0
        if not inside.any():
            continue
        if chance(generator) < BIAS_P:
            coarse = 0.15 * torch.randn((1, 1, 3, 3, 3), generator=generator).to(device)
            field = F.grid_sample(coarse, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
            values = torch.where(inside, field.exp() * (values + shift) - shift, values)
        if chance(generator) < GAMMA_P:
            gamma = math.exp(math.log(0.7) + (math.log(1.5) - math.log(0.7)) * chance(generator))
            low, high = values[inside].min(), values[inside].max()
            scaled = ((values - low) / (high - low).clamp(min=1e-6)).clamp(0, 1).pow(gamma)
            values = torch.where(inside, low + (high - low) * scaled, values)
        if chance(generator) < NOISE_P:
            noise = torch.randn(values.shape, generator=generator).to(device)
            values = torch.where(inside, values + 0.1 * chance(generator) * noise, values)
        gain, offset = 0.9 + 0.2 * chance(generator), -0.1 + 0.2 * chance(generator)
        sampled[channel] = torch.where(inside, values * gain + offset, values)
    return sampled


def build_batch(draws, device, generator):
    """Model inputs (N, 12, CUBE, CUBE) and labels (N, CUBE, CUBE) from several draws."""
    inputs, targets = [], []
    for draw in draws:
        image = torch.from_numpy(draw["image"]).to(device).permute(1, 0, 2, 3).float()
        labels = torch.from_numpy(draw["labels"]).to(device)
        image = thick_slices(image, generator)
        sampled, target, grid = sample_draw(image, labels, draw["box_low"], draw["origin"], draw["plane"],
                                            draw["centers"], random_transform(generator), device)
        sampled = scanner_effects(sampled, grid, generator)
        count = len(draw["centers"])
        # (sequence, slice, neighbor) to the model's sequence-major channel order.
        inputs.append(sampled.view(len(SEQUENCES), count, 3, CUBE, CUBE).permute(1, 0, 2, 3, 4).flatten(1, 2))
        targets.append(target)
    return torch.cat(inputs), torch.cat(targets)
