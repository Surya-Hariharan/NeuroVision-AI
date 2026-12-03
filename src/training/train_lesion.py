"""Train the RadImageNet lesion model and evaluate complete held-out MRI studies.

Run from the repository root with `python -m src.training.train_lesion`, or call
`train(build_parser().parse_args([...]))` from a notebook.
"""

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm.auto import tqdm

from src.data.build_lesion_cache import build, default_cache, load_raw_case, read_case, read_meta, read_stack
from src.lesion import PREPROCESSING, REGIONS, SEQUENCES, measurements, predict_mask, remove_small_enhancement
from src.models.lesion_segmenter import ARCHITECTURE, RADIMAGENET_SHA256, LesionSegmenter


ET_THRESHOLDS = (0, 50, 100, 200, 300, 500, 750, 1000)


def sample(indices, count, generator):
    """Draw without replacement when possible so a patient contributes distinct slices."""
    if len(indices) >= count:
        chosen = torch.randperm(len(indices), generator=generator)[:count]
    else:
        chosen = torch.randint(len(indices), (count,), generator=generator)
    return [indices[i] for i in chosen.tolist()]


def patient_repeats(row):
    """Rare groups (no enhancing tumor, smallest tumor-volume quartile) are drawn twice per epoch."""
    return 2 if float(row["enhancing_mask_mm3"]) == 0 or int(row["volume_quartile"]) == 1 else 1


class SliceSampler(Sampler):
    """Shuffle (patient, slice) pairs across patients so every batch mixes studies."""

    def __init__(self, rows, metas, tumor_slices, other_slices, seed):
        self.rows, self.metas = rows, metas
        self.tumor_slices, self.other_slices = tumor_slices, other_slices
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return sum(map(patient_repeats, self.rows)) * (self.tumor_slices + self.other_slices)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        pairs = []
        for index, (row, meta) in enumerate(zip(self.rows, self.metas)):
            tumor = meta["tumor_slices"] or meta["other_slices"]
            other = meta["other_slices"] or tumor
            for _ in range(patient_repeats(row)):
                for z in sample(tumor, self.tumor_slices, generator) + sample(other, self.other_slices, generator):
                    pairs.append((index, z))
        for i in torch.randperm(len(pairs), generator=generator).tolist():
            yield pairs[i]


class CachedSlices(Dataset):
    def __init__(self, cache, rows, metas):
        self.cache, self.rows, self.metas = cache, rows, metas

    def __getitem__(self, item):
        index, z = item
        return read_stack(self.cache, self.rows[index]["patient_id"], self.metas[index], z)


def augment(images, targets):
    """Random in-plane affine, left-right flip and per-sequence intensity change for each slice stack."""
    count, _, height, width = images.shape
    device = images.device

    def uniform(low, high, *shape):
        return torch.empty(*shape, device=device).uniform_(low, high)

    angle = uniform(-15, 15, count).deg2rad()
    scale = uniform(0.9, 1.1, count)
    shift = uniform(-0.05, 0.05, count, 2)
    flip = torch.where(uniform(0, 1, count) < 0.5, -1.0, 1.0)
    keep = uniform(0, 1, count) < 0.2  # Leave some stacks spatially unchanged apart from the flip.
    angle = torch.where(keep, 0.0, angle)
    scale = torch.where(keep, 1.0, scale)
    shift = torch.where(keep[:, None], 0.0, shift)
    theta = torch.zeros(count, 2, 3, device=device)
    # Normalized grid coordinates differ per axis, so rotation terms carry the aspect ratio.
    theta[:, 0, 0] = angle.cos() / scale * flip
    theta[:, 0, 1] = -angle.sin() / scale * height / width
    theta[:, 1, 0] = angle.sin() / scale * flip * width / height
    theta[:, 1, 1] = angle.cos() / scale
    theta[:, :, 2] = shift
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    images = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    targets = F.grid_sample(targets[:, None].float(), grid, mode="nearest", padding_mode="zeros",
                            align_corners=False)[:, 0]
    # Scanner and protocol variation: independent gain and offset per sequence, on brain voxels only.
    gain = uniform(0.9, 1.1, count, len(SEQUENCES), 1, 1, 1)
    offset = uniform(-0.1, 0.1, count, len(SEQUENCES), 1, 1, 1)
    stacked = images.unflatten(1, (len(SEQUENCES), 3))
    stacked = torch.where(stacked != 0, stacked * gain + offset, stacked)
    return stacked.flatten(1, 2), targets.long()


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
        tumor_free = ~truth.any(axis=(1, 2))
        score = {"dice": 2 * int((pred & truth).sum()) / total if total else 1.0,
                 "reference_ml": actual / 1000, "prediction_ml": predicted / 1000,
                 "volume_error_ml": abs(predicted - actual) / 1000,
                 "false_positive_ml_on_free_slices": int(pred[tumor_free].sum()) / 1000,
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


def with_et_threshold(case, min_voxels):
    """Scores after removing a small enhancing region. Whole tumor and core are unchanged."""
    enhancing = case["enhancing_tumor"]
    if not 0 < round(enhancing["prediction_ml"] * 1000) < min_voxels:
        return case
    changed = {**enhancing, "dice": 0.0 if enhancing["reference_present"] else 1.0,
               "prediction_ml": 0.0, "volume_error_ml": enhancing["reference_ml"],
               "false_positive_ml_on_free_slices": 0.0, "prediction_present": False}
    if "hd95_mm" in changed:
        changed.update(hd95_mm=None, extent_error_mm=None)
    return {**case, "enhancing_tumor": changed}


def summarize(cases):
    summary = {}
    for region in REGIONS:
        records = [case[region] for case in cases.values()]
        absent = [case for case in records if not case["reference_present"]]
        summary[region] = {
            "mean_dice": float(np.mean([case["dice"] for case in records])),
            "median_dice": float(np.median([case["dice"] for case in records])),
            "mean_abs_volume_error_ml": float(np.mean([case["volume_error_ml"] for case in records])),
            "mean_false_positive_ml_on_free_slices": float(np.mean(
                [case["false_positive_ml_on_free_slices"] for case in records])),
            "reference_absent_cases": len(absent),
            "reference_absent_false_positive_cases": sum(case["prediction_present"] for case in absent),
            "reference_only_cases": sum(case["reference_present"] and not case["prediction_present"]
                                        for case in records),
        }
        if "hd95_mm" in records[0]:
            hd95 = [case["hd95_mm"] for case in records if case["hd95_mm"] is not None]
            extents = [case["extent_error_mm"] for case in records if case["extent_error_mm"] is not None]
            summary[region]["mean_hd95_mm"] = float(np.mean(hd95)) if hd95 else None
            summary[region]["mean_abs_extent_error_mm"] = (
                {key: float(np.mean([extent[key] for extent in extents])) for key in extents[0]}
                if extents else None)
            summary[region]["paired_nonempty_cases"] = len(hd95)
    return summary


def group_report(cases, rows, audit_path):
    """Mean Dice per patient group. Groups are used for reporting only, never as model inputs."""
    audit = {}
    if Path(audit_path).is_file():
        with Path(audit_path).open(newline="", encoding="utf-8") as stream:
            audit = {row["patient_id"]: row for row in csv.DictReader(stream)}
    groups = {}
    for row in rows:
        patient = row["patient_id"]
        if patient not in cases:
            continue
        labels = {"volume_quartile": row["volume_quartile"],
                  "enhancing_tumor": "present" if float(row["enhancing_mask_mm3"]) else "absent"}
        for key in ("side", "file_type", "mask_mismatch"):
            if patient in audit:
                labels[key] = audit[patient][key]
        for key, value in labels.items():
            groups.setdefault(key, {}).setdefault(value, []).append(cases[patient])
    return {key: {value: {"patients": len(members),
                          **{region: float(np.mean([case[region]["dice"] for case in members]))
                             for region in REGIONS}}
                  for value, members in sorted(values.items())}
            for key, values in groups.items()}


def evaluate(model, load, rows, device, batch_size, name, distances=False, et_min_voxels=0):
    model.eval()
    cases = {}
    for row in tqdm(rows, desc=name, unit="study", mininterval=2, leave=False):
        volumes, labels = load(row)
        mask = predict_mask(model, volumes, device, batch_size)
        mask = remove_small_enhancement(mask, et_min_voxels)
        cases[row["patient_id"]] = volume_scores(mask, labels.numpy(), distances)
    return cases, summarize(cases)


def selection_cohort(rows, count, seed):
    """A fixed validation subset spread proportionally over enhancement presence and volume quartile."""
    order = np.random.default_rng(seed).permutation(len(rows))
    ranked = sorted((rows[i] for i in order),
                    key=lambda row: (float(row["enhancing_mask_mm3"]) > 0, int(row["volume_quartile"])))
    count = min(count, len(ranked))
    return [ranked[int(i)] for i in (np.arange(count) + 0.5) * len(ranked) / count]


def read_manifest(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    splits = {name: [row for row in rows if row["partition"] == name] for name in ("train", "validation", "test")}
    if not all(splits.values()) or len({row["patient_id"] for row in rows}) != len(rows):
        raise ValueError("Expected nonempty train, validation, and test splits with unique patient IDs.")
    return rows, splits


def save_atomic(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(args):
    validate_args(args)
    started = time.monotonic()
    # Leave a margin under the CLI parent's hard timeout for writing results.
    budget = args.hours * 3600 - 600
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("This training recipe requires CUDA. Use the torch-gpu environment.")
    torch.backends.cudnn.benchmark = True
    raw, output = Path(args.raw), Path(args.output)
    rows, splits = read_manifest(args.manifest)
    last = output / "last.pt"
    if args.resume:
        if not last.is_file():
            raise FileNotFoundError(f"Nothing to resume: {last} is missing.")
    else:
        output.mkdir(parents=True, exist_ok=False)
    cache = build(raw, splits["train"] + splits["validation"], args.cache)
    metas = [read_meta(cache, row["patient_id"]) for row in splits["train"]]
    sampler = SliceSampler(splits["train"], metas, args.tumor_slices, args.other_slices, args.seed)
    data = DataLoader(CachedSlices(cache, splits["train"], metas), batch_size=args.batch_size, sampler=sampler,
                      num_workers=args.workers, persistent_workers=False, pin_memory=True, drop_last=True)
    steps = len(data)

    model = LesionSegmenter()
    if not args.resume:
        model.initialize_encoder(args.weights)
    model.to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.encoder_lr},
        {"params": [p for name, p in model.named_parameters() if not name.startswith("encoder.")],
         "lr": args.decoder_lr},
    ], weight_decay=1e-4)
    # Linear warmup, then cosine decay to 1% over the planned steps. The plan shrinks after an
    # epoch if the time budget cannot fit every requested epoch plus held-out evaluation.
    plan = {"epochs": args.epochs}
    warmup = min(500, steps)

    def learning_rate_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, plan["epochs"] * steps - warmup))
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    scaler = torch.amp.GradScaler("cuda")
    # Checkpoint selection uses one fixed validation cohort. The full validation and test
    # partitions are evaluated after selection, from the raw files exactly as served.
    validation = selection_cohort(splits["validation"], args.selection_cases, args.seed)
    final_patients = len(splits["validation"]) + len(splits["test"])
    best, history, slowest_epoch, epoch = -1.0, [], 0.0, 0
    if args.resume:
        state = torch.load(last, map_location=device, weights_only=True)
        if state["preprocessing"] != PREPROCESSING or state["steps_per_epoch"] != steps:
            raise ValueError("The saved run used different preprocessing or batching.")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        plan["epochs"] = state["planned_epochs"]
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        best, history, epoch = state["best"], state["history"], state["epoch"]

    print(f"CUDA {torch.cuda.get_device_name()} | {len(splits['train'])} train patients | "
          f"{len(sampler)} slices/epoch | batch {args.batch_size} | {steps} steps | "
          f"up to {plan['epochs']} epochs | selection cohort {len(validation)} patients", flush=True)
    epochs_bar = tqdm(total=plan["epochs"], initial=epoch, desc="Training", unit="epoch")
    while epoch < plan["epochs"]:
        epoch += 1
        epoch_started = time.monotonic()
        sampler.epoch = epoch
        model.train()
        total = 0.0
        batches = tqdm(data, desc=f"Epoch {epoch}/{plan['epochs']}", unit="batch", mininterval=2, leave=False)
        for step, (images, targets) in enumerate(batches, 1):
            images, targets = augment(images.to(device, non_blocking=True), targets.to(device, non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                outputs = model(images, deep_supervision=True)
            loss = combined_loss(outputs, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.detach().item()
            batches.set_postfix(loss=f"{total / step:.4f}", lr=f"{schedule.get_last_lr()[1]:.2g}", refresh=False)

        selection_started = time.monotonic()
        _, selection = evaluate(model, lambda row: read_case(cache, row["patient_id"]), validation, device,
                                args.inference_batch, "Checkpoint validation")
        selection_seconds = time.monotonic() - selection_started
        mean_dice = float(np.mean([region["mean_dice"] for region in selection.values()]))
        history.append({"epoch": epoch, "train_loss": total / steps, "learning_rates": schedule.get_last_lr(),
                        "validation_dice": mean_dice,
                        **{f"validation_dice_{region}": scores["mean_dice"] for region, scores in selection.items()},
                        "minutes": (time.monotonic() - epoch_started) / 60})
        tqdm.write(f"Epoch {epoch}/{plan['epochs']} | loss {total / steps:.4f} | validation Dice {mean_dice:.4f} | "
                   + " ".join(f"{region} {scores['mean_dice']:.3f}" for region, scores in selection.items()))
        checkpoint = {"state_dict": model.state_dict(), "epoch": epoch, "architecture": ARCHITECTURE,
                      "preprocessing": PREPROCESSING, "radimagenet_sha256": RADIMAGENET_SHA256}
        if mean_dice > best:
            best = mean_dice
            save_atomic(checkpoint, output / "best.pt")
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        # Held-out evaluation reloads raw files and adds HD95: about three times the selection cost per study.
        slowest_epoch = max(slowest_epoch, time.monotonic() - epoch_started)
        reserve = 3 * selection_seconds / len(validation) * final_patients + 600
        affordable = epoch + int((budget - (time.monotonic() - started) - reserve) // slowest_epoch)
        if affordable < plan["epochs"]:
            plan["epochs"] = max(epoch, affordable)
            tqdm.write(f"Time budget: training ends after epoch {plan['epochs']} to keep "
                       f"{reserve / 60:.0f} min for held-out evaluation.")
            epochs_bar.total = plan["epochs"]
        save_atomic({**checkpoint, "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                     "scaler": scaler.state_dict(), "best": best, "history": history,
                     "planned_epochs": plan["epochs"], "steps_per_epoch": steps}, last)
        epochs_bar.update(1)
        epochs_bar.set_postfix(dice=f"{mean_dice:.4f}", best=f"{best:.4f}")
    epochs_bar.close()
    return finish(model, args, device, rows, splits, validation, history, started)


def finish(model, args, device, rows, splits, selection, history, started):
    """Tune postprocessing on validation, then evaluate the selected checkpoint on the untouched test set."""
    raw, output = Path(args.raw), Path(args.output)
    best = torch.load(output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best["state_dict"])

    def load(row):
        return load_raw_case(raw, row)

    cases, _ = evaluate(model, load, splits["validation"], device, args.inference_batch, "validation", True)
    scores = {threshold: float(np.mean([with_et_threshold(case, threshold)["enhancing_tumor"]["dice"]
                                        for case in cases.values()]))
              for threshold in ET_THRESHOLDS}
    threshold = max(ET_THRESHOLDS, key=lambda value: (scores[value], -value))
    validation_cases = {patient: with_et_threshold(case, threshold) for patient, case in cases.items()}
    test_cases, _ = evaluate(model, load, splits["test"], device, args.inference_batch, "test", True, threshold)
    save_atomic({**best, "et_min_voxels": threshold}, output / "best.pt")

    audit = Path(args.manifest).with_name("case_audit.csv")
    metrics = {"selected_epoch": best["epoch"], "architecture": ARCHITECTURE, "preprocessing": PREPROCESSING,
               "history": history, "selection_patients": [row["patient_id"] for row in selection],
               "config": {key: value for key, value in vars(args).items() if key != "worker"},
               "train_patients": len(splits["train"]), "et_min_voxels": threshold,
               "validation_enhancing_dice_by_threshold": scores}
    for name, results in (("validation", validation_cases), ("test", test_cases)):
        (output / f"{name}_cases.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        metrics[name] = {"patients": len(results), "regions": summarize(results),
                         "groups": group_report(results, rows, audit)}
    metrics["elapsed_hours"] = (time.monotonic() - started) / 3600
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Done in {metrics['elapsed_hours']:.2f} h. Selected epoch {metrics['selected_epoch']}. "
          + " ".join(f"test {region} Dice {value['mean_dice']:.3f}"
                     for region, value in metrics["test"]["regions"].items()), flush=True)
    return metrics


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="artifacts/pretrained/radimagenet-resnet50.pt")
    parser.add_argument("--manifest", default="artifacts/dataset_split/patients.csv")
    parser.add_argument("--raw", default="data/raw/brats2021")
    parser.add_argument("--cache", default=str(default_cache()), help="Preprocessed slice cache (about 35 GB).")
    parser.add_argument("--output", default="results/radimagenet_lesion")
    parser.add_argument("--resume", action="store_true", help="Continue the run in --output from last.pt.")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Upper bound. Fewer epochs run if the time budget cannot fit them.")
    parser.add_argument("--batch-size", type=int, default=16, help="Slice stacks per step, mixed across patients.")
    parser.add_argument("--tumor-slices", type=int, default=8, help="Tumor-containing slices per patient draw.")
    parser.add_argument("--other-slices", type=int, default=4, help="Other brain slices per patient draw.")
    parser.add_argument("--encoder-lr", type=float, default=5e-5)
    parser.add_argument("--decoder-lr", type=float, default=5e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--selection-cases", type=int, default=64)
    parser.add_argument("--inference-batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hours", type=float, default=10)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser


def validate_args(args):
    if (not (0 < args.hours <= 10)
            or min(args.epochs, args.batch_size, args.selection_cases, args.inference_batch, args.tumor_slices) < 1
            or args.other_slices < 0 or args.workers < 0):
        raise ValueError("Use 0 < hours <= 10, positive epochs and batch sizes, and nonnegative workers.")


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        validate_args(args)
    except ValueError as error:
        parser.error(str(error))
    if args.worker:
        train(args)
        return
    try:
        result = subprocess.run([sys.executable, "-u", "-m", __spec__.name, *sys.argv[1:], "--worker"],
                                timeout=args.hours * 3600)
    except subprocess.TimeoutExpired:
        parser.exit(124, "Training budget reached. Saved checkpoints are retained; use --resume.\n")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
