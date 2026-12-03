"""Train the lesion segmenter and evaluate it on held-out patients. Called from notebook 02.

    settings = TrainingSettings(epochs=30)
    train(settings)          # saves best.pt, last.pt and history.json, with tqdm progress
    evaluate_run(settings)   # tunes postprocessing on validation, scores the test set once
"""

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from src.data.build_lesion_cache import build, default_cache, load_raw_case, read_box, read_case, read_meta
from src.lesion import PLANES, PREPROCESSING, REGIONS, measurements, predict_study, remove_small_enhancement
from src.models.lesion_segmenter import ARCHITECTURE, RADIMAGENET_SHA256, LesionSegmenter
from src.training.augmentation import PLANE_WEIGHTS, build_batch


ROOT = Path(__file__).resolve().parents[2]
SLICES_PER_DRAW = 4
DRAWS_PER_PATIENT = 3
TUMOR_FRACTION = 2 / 3
ET_THRESHOLDS = (0, 50, 100, 200, 300, 500, 750, 1000)


@dataclass
class TrainingSettings:
    output: str = str(ROOT / "results/radimagenet_lesion")
    weights: str = str(ROOT / "artifacts/pretrained/radimagenet-resnet50.pt")
    manifest: str = str(ROOT / "artifacts/dataset_split/patients.csv")
    raw: str = str(ROOT / "data/raw/brats2021")
    cache: str = str(default_cache())
    epochs: int = 30
    batch_size: int = 16            # slices per step: 4 slices from each of 4 patients
    encoder_lr: float = 5e-5
    decoder_lr: float = 5e-4
    workers: int = 2                # each Windows worker commits about 2.6 GB of virtual memory
    selection_patients: int = 64    # fixed validation patients for picking the best epoch
    seed: int = 42
    resume: bool = False


# ----------------------------------------------------------------------------- data

def read_manifest(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    splits = {name: [row for row in rows if row["partition"] == name] for name in ("train", "validation", "test")}
    if not all(splits.values()) or len({row["patient_id"] for row in rows}) != len(rows):
        raise ValueError("Expected nonempty train, validation and test splits with unique patient IDs.")
    return rows, splits


def patient_repeats(row):
    """Patients without enhancing tumor, or with the smallest tumors, are drawn twice per epoch."""
    return 2 if float(row["enhancing_mask_mm3"]) == 0 or int(row["volume_quartile"]) == 1 else 1


def epoch_draws(rows, metas, seed):
    """Shuffled (patient, plane, slice indices) draws for one epoch. Two thirds of slices contain tumor."""
    generator = torch.Generator().manual_seed(seed)
    planes, weights = list(PLANE_WEIGHTS), torch.tensor(list(PLANE_WEIGHTS.values()))
    draws = []
    for index, (row, meta) in enumerate(zip(rows, metas)):
        for _ in range(patient_repeats(row) * DRAWS_PER_PATIENT):
            plane = planes[int(torch.multinomial(weights, 1, generator=generator))]
            tumor = meta["planes"][plane]["tumor"] or meta["planes"][plane]["other"]
            other = meta["planes"][plane]["other"] or tumor
            centers = []
            for _ in range(SLICES_PER_DRAW):
                pool = tumor if float(torch.rand((), generator=generator)) < TUMOR_FRACTION else other
                centers.append(pool[int(torch.randint(len(pool), (), generator=generator))])
            draws.append((index, plane, centers))
    return [draws[i] for i in torch.randperm(len(draws), generator=generator).tolist()]


class CachedDraws(Dataset):
    """Loads the cached brain box for each draw; geometry and augmentation run on the GPU."""

    def __init__(self, cache, rows, metas, draws):
        self.cache, self.rows, self.metas, self.draws = cache, rows, metas, draws

    def __len__(self):
        return len(self.draws)

    def __getitem__(self, item):
        index, plane, centers = self.draws[item]
        meta = self.metas[index]
        image, labels = read_box(self.cache, self.rows[index]["patient_id"])
        return {"image": image, "labels": labels, "box_low": [b[0] for b in meta["box"]],
                "origin": meta["cube_origin"], "plane": plane, "centers": centers}


def selection_cohort(rows, count, seed):
    """A fixed validation subset spread over enhancement presence and tumor-volume quartile."""
    order = np.random.default_rng(seed).permutation(len(rows))
    ranked = sorted((rows[i] for i in order),
                    key=lambda row: (float(row["enhancing_mask_mm3"]) > 0, int(row["volume_quartile"])))
    count = min(count, len(ranked))
    return [ranked[int(i)] for i in (np.arange(count) + 0.5) * len(ranked) / count]


# ----------------------------------------------------------------------------- loss

def region_loss(logits, targets):
    """Cross-entropy plus soft Dice on whole tumor, tumor core and enhancing tumor."""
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


# ----------------------------------------------------------------------------- metrics

def volume_scores(prediction, target, distances=False):
    """Dice, volumes and false positives per region; HD95 and extent error when `distances`."""
    results = {}
    for region, classes in REGIONS.items():
        pred, truth = np.isin(prediction, classes), np.isin(target, classes)
        predicted, actual = int(pred.sum()), int(truth.sum())
        score = {"dice": 2 * int((pred & truth).sum()) / (predicted + actual) if predicted + actual else 1.0,
                 "reference_ml": actual / 1000, "prediction_ml": predicted / 1000,
                 "volume_error_ml": abs(predicted - actual) / 1000,
                 "false_positive_ml_on_free_slices": int(pred[~truth.any(axis=(1, 2))].sum()) / 1000,
                 "reference_present": bool(actual), "prediction_present": bool(predicted)}
        if distances:
            score["hd95_mm"], score["extent_error_mm"] = None, None
            if predicted and actual:
                bounds = [np.flatnonzero((pred | truth).any(axis=tuple(i for i in range(3) if i != axis)))
                          for axis in range(3)]
                crop = tuple(slice(index[0], index[-1] + 1) for index in bounds)
                p, t = (pred ^ binary_erosion(pred))[crop], (truth ^ binary_erosion(truth))[crop]
                score["hd95_mm"] = float(max(np.percentile(distance_transform_edt(~p)[t], 95),
                                             np.percentile(distance_transform_edt(~t)[p], 95)))
                ours = measurements(prediction.transpose(2, 1, 0), np.eye(4))[region]["extent_mm"]
                reference = measurements(target.transpose(2, 1, 0), np.eye(4))[region]["extent_mm"]
                score["extent_error_mm"] = {key: abs(ours[key] - reference[key]) for key in reference}
        results[region] = score
    return results


def summarize(cases):
    summary = {}
    for region in REGIONS:
        records = [case[region] for case in cases.values()]
        absent = [case for case in records if not case["reference_present"]]
        hd95 = [case["hd95_mm"] for case in records if case.get("hd95_mm") is not None]
        summary[region] = {
            "mean_dice": float(np.mean([case["dice"] for case in records])),
            "median_dice": float(np.median([case["dice"] for case in records])),
            "mean_abs_volume_error_ml": float(np.mean([case["volume_error_ml"] for case in records])),
            "mean_false_positive_ml_on_free_slices": float(np.mean(
                [case["false_positive_ml_on_free_slices"] for case in records])),
            "reference_absent_cases": len(absent),
            "reference_absent_false_positive_cases": sum(case["prediction_present"] for case in absent),
            "mean_hd95_mm": float(np.mean(hd95)) if hd95 else None,
        }
    return summary


def group_report(cases, rows, folder):
    """Mean Dice per patient group (size, enhancement, side, file type, acquisition). Reporting only."""
    tables = {}
    for name in ("case_audit.csv", "acquisition.csv"):
        path = Path(folder) / name
        if path.is_file():
            tables[name] = pd.read_csv(path).set_index("patient_id")
    groups = {}
    for row in rows:
        patient = row["patient_id"]
        if patient not in cases:
            continue
        labels = {"volume_quartile": row["volume_quartile"],
                  "enhancing_tumor": "present" if float(row["enhancing_mask_mm3"]) else "absent"}
        if "case_audit.csv" in tables:
            labels.update(tables["case_audit.csv"].loc[patient, ["side", "file_type", "mask_mismatch"]].to_dict())
        if "acquisition.csv" in tables:
            kinds = tables["acquisition.csv"].loc[patient, [f"{n}_acquisition" for n in ("flair", "t1", "t1ce", "t2")]]
            labels.update(kinds.to_dict())
            thick = int((kinds != "sharp").sum())
            labels["thick_sequences"] = "0" if thick == 0 else "1-2" if thick <= 2 else "3-4"
        for key, value in labels.items():
            groups.setdefault(key, {}).setdefault(str(value), []).append(cases[patient])
    return {key: {value: {"patients": len(members),
                          **{region: float(np.mean([case[region]["dice"] for case in members])) for region in REGIONS}}
                  for value, members in sorted(values.items())}
            for key, values in groups.items()}


def remove_small_et_scores(case, min_voxels):
    """Scores after relabelling a predicted enhancing region smaller than `min_voxels`."""
    enhancing = case["enhancing_tumor"]
    if not 0 < round(enhancing["prediction_ml"] * 1000) < min_voxels:
        return case
    changed = {**enhancing, "dice": 0.0 if enhancing["reference_present"] else 1.0, "prediction_ml": 0.0,
               "volume_error_ml": enhancing["reference_ml"], "false_positive_ml_on_free_slices": 0.0,
               "prediction_present": False, "hd95_mm": None, "extent_error_mm": None}
    return {**case, "enhancing_tumor": changed}


def evaluate(model, load, rows, device, name, distances=False, et_min_voxels=0):
    """Segment each whole study with all planes fused and score it against the reference."""
    model.eval()
    cases = {}
    for row in tqdm(rows, desc=name, unit="study", leave=False):
        volumes, labels = load(row)
        mask, details = predict_study(model, volumes, device, PLANES, 16)
        mask = remove_small_enhancement(mask, et_min_voxels)
        cases[row["patient_id"]] = {**volume_scores(mask, labels.numpy(), distances),
                                    "plane_disagreement": details["plane_disagreement"]}
    return cases


# ----------------------------------------------------------------------------- training

def save(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(settings):
    """Train with tqdm epoch and batch bars. The best epoch by validation Dice is saved as best.pt."""
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("Training needs a CUDA GPU. Select the torch-gpu kernel.")
    torch.manual_seed(settings.seed)
    torch.backends.cudnn.benchmark = True
    output = Path(settings.output)
    if settings.resume and not (output / "last.pt").is_file():
        raise FileNotFoundError(f"Nothing to resume in {output}.")
    if not settings.resume and output.exists():
        raise FileExistsError(f"{output} exists. Choose a new output folder or set resume=True.")
    output.mkdir(parents=True, exist_ok=True)
    rows, splits = read_manifest(settings.manifest)
    cache = build(settings.raw, splits["train"] + splits["validation"], settings.cache)
    train_rows = splits["train"]
    metas = [read_meta(cache, row["patient_id"]) for row in train_rows]
    validation = selection_cohort(splits["validation"], settings.selection_patients, settings.seed)
    draws_per_step = settings.batch_size // SLICES_PER_DRAW
    steps = len(epoch_draws(train_rows, metas, settings.seed)) // draws_per_step

    model = LesionSegmenter()
    if not settings.resume:
        model.initialize_encoder(settings.weights)
    model.to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": settings.encoder_lr},
        {"params": [p for name, p in model.named_parameters() if not name.startswith("encoder.")],
         "lr": settings.decoder_lr},
    ], weight_decay=1e-4)
    warmup, total_steps = min(500, steps), settings.epochs * steps

    def learning_rate_factor(step):
        """Linear warmup, then cosine decay to 1%."""
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    scaler = torch.amp.GradScaler("cuda")
    generator = torch.Generator().manual_seed(settings.seed)
    best, history, start = -1.0, [], 1
    if settings.resume:
        state = torch.load(output / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        generator.set_state(state["generator"].cpu())  # the RNG state must be a CPU tensor
        best, history, start = state["best"], state["history"], state["epoch"] + 1

    print(f"{torch.cuda.get_device_name()} | {len(train_rows)} training patients | {steps} steps per epoch | "
          f"checkpoint chosen on {len(validation)} validation patients")
    for epoch in tqdm(range(start, settings.epochs + 1), desc="Training", unit="epoch",
                      initial=start - 1, total=settings.epochs):
        dataset = CachedDraws(cache, train_rows, metas, epoch_draws(train_rows, metas, settings.seed + epoch))
        loader = DataLoader(dataset, batch_size=draws_per_step, num_workers=settings.workers,
                            collate_fn=list, drop_last=True)
        model.train()
        total = 0.0
        batches = tqdm(loader, desc=f"Epoch {epoch}", unit="batch", leave=False)
        for step, draws in enumerate(batches, 1):
            images, targets = build_batch(draws, device, generator)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss = combined_loss(model(images, deep_supervision=True), targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item()
            batches.set_postfix(loss=f"{total / step:.4f}")

        cases = evaluate(model, lambda row: read_case(cache, row["patient_id"]), validation, device, "Validation")
        dice = {region: scores["mean_dice"] for region, scores in summarize(cases).items()}
        mean_dice = float(np.mean(list(dice.values())))
        history.append({"epoch": epoch, "train_loss": total / steps, "validation_dice": mean_dice,
                        **{f"validation_dice_{region}": value for region, value in dice.items()}})
        tqdm.write(f"Epoch {epoch} | loss {total / steps:.4f} | validation Dice {mean_dice:.4f} | "
                   + " ".join(f"{region} {value:.3f}" for region, value in dice.items()))
        checkpoint = {"state_dict": model.state_dict(), "epoch": epoch, "architecture": ARCHITECTURE,
                      "preprocessing": PREPROCESSING, "planes": list(PLANES),
                      "radimagenet_sha256": RADIMAGENET_SHA256}
        if mean_dice > best:
            best = mean_dice
            save(checkpoint, output / "best.pt")
        save({**checkpoint, "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
              "scaler": scaler.state_dict(), "generator": generator.get_state(), "best": best,
              "history": history}, output / "last.pt")
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (output / "settings.json").write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
    return history


def evaluate_run(settings):
    """Tune postprocessing on all validation patients, then score the untouched test set once."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(settings.output)
    rows, splits = read_manifest(settings.manifest)
    best = torch.load(output / "best.pt", map_location=device, weights_only=True)
    model = LesionSegmenter()
    model.load_state_dict(best["state_dict"])
    model.to(device)

    def load(row):
        return load_raw_case(settings.raw, row)

    validation = evaluate(model, load, splits["validation"], device, "Validation", distances=True)
    # Smallest enhancing region worth keeping, chosen on validation only.
    by_threshold = {t: float(np.mean([remove_small_et_scores(c, t)["enhancing_tumor"]["dice"]
                                      for c in validation.values()])) for t in ET_THRESHOLDS}
    threshold = max(ET_THRESHOLDS, key=lambda t: (by_threshold[t], -t))
    validation = {patient: remove_small_et_scores(case, threshold) for patient, case in validation.items()}
    # Warn in the app when the planes disagree more than on 95% of validation studies.
    disagreement = np.array([case["plane_disagreement"] for case in validation.values()])
    warning = float(np.quantile(disagreement, 0.95))
    test = evaluate(model, load, splits["test"], device, "Test", distances=True, et_min_voxels=threshold)
    save({**best, "et_min_voxels": threshold, "disagreement_warning": warning}, output / "best.pt")

    folder = Path(settings.manifest).parent
    metrics = {"selected_epoch": best["epoch"], "architecture": ARCHITECTURE, "preprocessing": PREPROCESSING,
               "et_min_voxels": threshold, "validation_enhancing_dice_by_threshold": by_threshold,
               "disagreement_warning": warning}
    for name, cases in (("validation", validation), ("test", test)):
        (output / f"{name}_cases.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
        metrics[name] = {"patients": len(cases), "regions": summarize(cases),
                         "groups": group_report(cases, rows, folder)}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
