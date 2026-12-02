"""Train the RadImageNet lesion model and evaluate complete held-out MRI studies."""

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.lesion import REGIONS, SEQUENCES, measurements, predict_mask, prepare_labels, prepare_study, slice_batch
from src.models.lesion_segmenter import ARCHITECTURE, RADIMAGENET_SHA256, LesionSegmenter


def load_case(raw, row):
    images = {key: nib.load(raw / row[key]) for key in SEQUENCES}
    volumes, reference = prepare_study(images)
    labels = prepare_labels(nib.load(raw / row["seg"]), reference)
    return volumes, labels


def sample(indices, count):
    """Draw without replacement when possible so a patient contributes distinct slices."""
    if len(indices) >= count:
        return indices[torch.randperm(len(indices))[:count]]
    return indices[torch.randint(len(indices), (count,))]


def augment(images, targets):
    """Random in-plane affine, left-right flip and per-sequence intensity change for each slice stack."""
    count = len(images)
    angle = torch.empty(count).uniform_(-15, 15).deg2rad()
    scale = torch.empty(count).uniform_(0.9, 1.1)
    shift = torch.empty(count, 2).uniform_(-0.05, 0.05)
    flip = torch.where(torch.rand(count) < 0.5, -1.0, 1.0)
    keep = torch.rand(count) < 0.2  # Leave some stacks spatially unchanged apart from the flip.
    angle[keep], scale[keep], shift[keep] = 0.0, 1.0, 0.0
    theta = torch.zeros(count, 2, 3)
    theta[:, 0, 0] = angle.cos() / scale * flip
    theta[:, 0, 1] = -angle.sin() / scale
    theta[:, 1, 0] = angle.sin() / scale * flip
    theta[:, 1, 1] = angle.cos() / scale
    theta[:, :, 2] = shift
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    images = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    targets = F.grid_sample(targets[:, None].float(), grid, mode="nearest", padding_mode="zeros",
                            align_corners=False)[:, 0]
    # Scanner and protocol variation: independent gain and offset per sequence, on brain voxels only.
    gain = torch.empty(count, len(SEQUENCES), 1, 1, 1).uniform_(0.9, 1.1)
    offset = torch.empty(count, len(SEQUENCES), 1, 1, 1).uniform_(-0.1, 0.1)
    stacked = images.unflatten(1, (len(SEQUENCES), 3))
    stacked = torch.where(stacked != 0, stacked * gain + offset, stacked)
    return stacked.flatten(1, 2), targets.long()


class TrainingCases(Dataset):
    def __init__(self, raw, rows, tumor_slices, other_slices):
        self.raw = raw
        self.rows = rows
        self.tumor_slices = tumor_slices
        self.other_slices = other_slices

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        volumes, labels = load_case(self.raw, self.rows[index])
        tumor = labels.flatten(1).any(1)
        brain = volumes[0].flatten(1).any(1)
        positive = tumor.nonzero().flatten()
        negative = (brain & ~tumor).nonzero().flatten()
        negative = negative if len(negative) else brain.nonzero().flatten()
        if not len(positive):
            positive = negative
        centers = torch.cat((sample(positive, self.tumor_slices), sample(negative, self.other_slices)))
        images = slice_batch(volumes, centers)
        targets = F.interpolate(labels[centers, None].float(), size=images.shape[-2:], mode="nearest-exact")[:, 0]
        return augment(images, targets)


def region_loss(logits, targets):
    """Cross-entropy plus soft Dice on the nested BraTS evaluation regions."""
    probability = logits.float().softmax(1)
    dice = []
    for classes in REGIONS.values():
        prediction = probability[:, classes].sum(1)
        reference = torch.isin(targets, torch.tensor(classes, device=targets.device))
        overlap = (prediction * reference).sum()
        dice.append((2 * overlap + 1) / (prediction.sum() + reference.sum() + 1))
    return F.cross_entropy(logits.float(), targets) + 1 - torch.stack(dice).mean()


def combined_loss(outputs, targets):
    """Full-resolution loss plus down-weighted deep supervision at 1/4 and 1/2 resolution."""
    logits, auxiliary = outputs
    total = region_loss(logits, targets)
    for weight, aux in zip((0.25, 0.5), auxiliary):
        aux = F.interpolate(aux.float(), size=targets.shape[-2:], mode="bilinear", align_corners=False)
        total = total + weight * region_loss(aux, targets)
    return total / 1.75


def volume_scores(prediction, target, distances=False):
    results = {}
    for region, classes in REGIONS.items():
        pred, truth = np.isin(prediction, classes), np.isin(target, classes)
        predicted, actual = int(pred.sum()), int(truth.sum())
        total = predicted + actual
        score = {"dice": 2 * int((pred & truth).sum()) / total if total else 1.0,
                 "volume_error_ml": abs(predicted - actual) / 1000,
                 "reference_present": bool(actual), "prediction_present": bool(predicted)}
        if distances:
            score["hd95_mm"] = None
            if predicted and actual:
                pred_surface = pred ^ binary_erosion(pred)
                truth_surface = truth ^ binary_erosion(truth)
                # Crop to the joint foreground bounding box to bound distance-transform memory.
                bounds = [np.flatnonzero((pred | truth).any(axis=tuple(i for i in range(3) if i != axis)))
                          for axis in range(3)]
                crop = tuple(slice(index[0], index[-1] + 1) for index in bounds)
                p, t = pred_surface[crop], truth_surface[crop]
                score["hd95_mm"] = float(max(np.percentile(distance_transform_edt(~p)[t], 95),
                                             np.percentile(distance_transform_edt(~t)[p], 95)))
            affine = np.eye(4)
            pred_extent = measurements(prediction.transpose(2, 1, 0), affine)[region]["extent_mm"]
            ref_extent = measurements(target.transpose(2, 1, 0), affine)[region]["extent_mm"]
            score["extent_error_mm"] = ({key: abs(pred_extent[key] - ref_extent[key]) for key in ref_extent}
                                        if pred_extent and ref_extent else None)
        results[region] = score
    return results


def evaluate(model, raw, rows, device, batch_size, name, distances=False):
    model.eval()
    cases = {}
    for row in tqdm(rows, desc=name, unit="study", mininterval=5):
        volumes, labels = load_case(raw, row)
        mask = predict_mask(model, volumes, device, batch_size)
        cases[row["patient_id"]] = volume_scores(mask, labels.numpy(), distances)
    summary = {}
    for region in REGIONS:
        records = [case[region] for case in cases.values()]
        summary[region] = {"mean_dice": float(np.mean([case["dice"] for case in records])),
                           "mean_abs_volume_error_ml": float(np.mean([case["volume_error_ml"] for case in records])),
                           "reference_only_cases": sum(case["reference_present"] and not case["prediction_present"] for case in records),
                           "prediction_only_cases": sum(case["prediction_present"] and not case["reference_present"] for case in records)}
        if distances:
            hd95 = [case["hd95_mm"] for case in records if case["hd95_mm"] is not None]
            extents = [case["extent_error_mm"] for case in records if case["extent_error_mm"] is not None]
            summary[region]["mean_hd95_mm"] = float(np.mean(hd95)) if hd95 else None
            summary[region]["mean_abs_extent_error_mm"] = (
                {key: float(np.mean([extent[key] for extent in extents])) for key in extents[0]}
                if extents else None
            )
            summary[region]["paired_nonempty_cases"] = len(hd95)
    return cases, summary


def train(args):
    started = time.monotonic()
    # Leave a margin under the parent's hard timeout for writing results.
    budget = args.hours * 3600 - 600
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("This training recipe requires CUDA. Use the torch-gpu environment.")
    raw = Path(args.raw)
    with Path(args.manifest).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    splits = {name: [row for row in rows if row["partition"] == name] for name in ("train", "validation", "test")}
    if not all(splits.values()) or len({row["patient_id"] for row in rows}) != len(rows):
        raise ValueError("Expected nonempty train, validation, and test splits with unique patient IDs.")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    model = LesionSegmenter()
    model.initialize_encoder(args.weights)
    model.to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.encoder_lr},
        {"params": [p for name, p in model.named_parameters() if not name.startswith("encoder.")],
         "lr": args.decoder_lr},
    ], weight_decay=1e-4)
    data = DataLoader(TrainingCases(raw, splits["train"], args.tumor_slices, args.other_slices),
                      batch_size=1, shuffle=True, num_workers=args.workers,
                      persistent_workers=args.workers > 0, pin_memory=True)
    # Linear warmup, then cosine decay to 1% over the planned steps. The plan shrinks after an
    # epoch if the time budget cannot fit every requested epoch plus held-out evaluation.
    plan = {"epochs": args.epochs}
    warmup = min(500, len(data))

    def learning_rate_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, plan["epochs"] * len(data) - warmup))
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    scaler = torch.amp.GradScaler("cuda")
    # Keep the same validation patients for checkpoint selection. The full validation and test
    # partitions are evaluated after model selection, at native voxel resolution.
    validation = np.random.default_rng(args.seed).permutation(splits["validation"])[:args.selection_cases]
    final_patients = len(splits["validation"]) + len(splits["test"])
    best = -1.0
    history = []
    slowest_epoch = 0.0
    print(f"CUDA {torch.cuda.get_device_name()} | {len(data)} patients/epoch | "
          f"{args.tumor_slices}+{args.other_slices} slices/patient | up to {args.epochs} epochs | "
          f"selection cohort {len(validation)} patients", flush=True)
    epoch = 0
    while epoch < plan["epochs"]:
        epoch += 1
        epoch_started = time.monotonic()
        model.train()
        total = 0.0
        progress = tqdm(data, desc=f"Epoch {epoch}/{plan['epochs']}", unit="study", mininterval=2)
        for step, (images, targets) in enumerate(progress, 1):
            optimizer.zero_grad(set_to_none=True)
            targets = targets[0].to(device, non_blocking=True)
            with torch.autocast("cuda"):
                outputs = model(images[0].to(device, non_blocking=True), deep_supervision=True)
            loss = combined_loss(outputs, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.detach().item()
            progress.set_postfix(loss=f"{total / step:.4f}", decoder_lr=f"{schedule.get_last_lr()[1]:.2g}",
                                 refresh=False)
        selection_started = time.monotonic()
        _, selection = evaluate(model, raw, validation, device, args.inference_batch, "Checkpoint validation")
        selection_seconds = time.monotonic() - selection_started
        mean_dice = float(np.mean([region["mean_dice"] for region in selection.values()]))
        history.append({"epoch": epoch, "train_loss": total / len(data),
                        "learning_rates": schedule.get_last_lr(), "validation_dice": mean_dice,
                        **{f"validation_dice_{region}": scores["mean_dice"] for region, scores in selection.items()}})
        print(f"Epoch {epoch}/{plan['epochs']} | loss {total / len(data):.4f} | validation Dice {mean_dice:.4f} | "
              + " ".join(f"{region} {scores['mean_dice']:.3f}" for region, scores in selection.items()), flush=True)
        if mean_dice > best:
            best = mean_dice
            temporary = output / "checkpoint.tmp"
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "architecture": ARCHITECTURE,
                        "radimagenet_sha256": RADIMAGENET_SHA256}, temporary)
            temporary.replace(output / "best.pt")
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        # Held-out evaluation with HD95 costs about twice the selection pass per patient.
        slowest_epoch = max(slowest_epoch, time.monotonic() - epoch_started)
        reserve = 2 * selection_seconds / len(validation) * final_patients + 600
        remaining = budget - (time.monotonic() - started) - reserve
        affordable = epoch + int(remaining // slowest_epoch)
        if affordable < plan["epochs"]:
            plan["epochs"] = max(epoch, affordable)
            print(f"Time budget: training ends after epoch {plan['epochs']} to keep "
                  f"{reserve / 60:.0f} min for held-out evaluation.", flush=True)

    best_file = torch.load(output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_file["state_dict"])
    metrics = {"selected_epoch": best_file["epoch"], "architecture": ARCHITECTURE, "history": history,
               "selection_patients": [row["patient_id"] for row in validation],
               "config": {key: value for key, value in vars(args).items() if key != "worker"},
               "train_patients": len(splits["train"])}
    for name in ("validation", "test"):
        cases, summary = evaluate(model, raw, splits[name], device, args.inference_batch, name, distances=True)
        (output / f"{name}_cases.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
        metrics[name] = {"patients": len(cases), "regions": summary}
    metrics["elapsed_hours"] = (time.monotonic() - started) / 3600
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Done in {metrics['elapsed_hours']:.2f} h. Selected epoch {metrics['selected_epoch']}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--manifest", default="artifacts/dataset_split/patients.csv")
    parser.add_argument("--raw", default="data/raw/brats2021")
    parser.add_argument("--output", default="results/radimagenet_lesion")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Upper bound. Fewer epochs run if the time budget cannot fit them.")
    parser.add_argument("--tumor-slices", type=int, default=8, help="Tumor-containing slices per patient step.")
    parser.add_argument("--other-slices", type=int, default=4, help="Other brain slices per patient step.")
    parser.add_argument("--encoder-lr", type=float, default=5e-5)
    parser.add_argument("--decoder-lr", type=float, default=5e-4)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--selection-cases", type=int, default=24)
    parser.add_argument("--inference-batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hours", type=float, default=10)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (not (0 < args.hours <= 10)
            or min(args.epochs, args.selection_cases, args.inference_batch, args.tumor_slices) < 1
            or args.other_slices < 0 or args.workers < 0):
        parser.error("Use 0 < hours <= 10, positive epochs and batch sizes, and nonnegative workers.")
    if args.worker:
        train(args)
        return
    try:
        result = subprocess.run([sys.executable, "-u", "-m", __spec__.name, *sys.argv[1:], "--worker"],
                                timeout=args.hours * 3600)
    except subprocess.TimeoutExpired:
        parser.exit(124, "Training budget reached. Any saved best checkpoint is retained.\n")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
