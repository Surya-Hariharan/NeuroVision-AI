"""Prepare features, train the FLAIR classifier, and evaluate the selected checkpoint."""

import csv
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import nibabel as nib
import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from src.flair import ENCODER_BATCH_SIZE, MASK_AREA_MM2, PREPROCESSING, VOLUME_SHAPE, axial_batches, prepare_flair
from src.models.resnet_baseline import BaselineResNet34


PARTITIONS = ("train", "validation", "test")
SEED = 42


def read_inputs(index, raw):
    with (index / "patients.csv").open(newline="", encoding="utf-8") as stream:
        patients = list(csv.DictReader(stream))
    cases = {row["patient_id"]: row for row in patients}
    if len(cases) != len(patients) or {row["partition"] for row in patients} != set(PARTITIONS):
        raise ValueError("The manifest must assign each patient to exactly one partition.")

    partitions = {}
    for partition in PARTITIONS:
        area = {}
        with gzip.open(index / partition / "axial.csv.gz", "rt", newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                case = row["patient_id"]
                if cases[case]["partition"] != partition or row["partition"] != partition or row["stored_axis"] != "2":
                    raise ValueError(f"Mismatched axial assignment for {case}.")
                case_area = area.setdefault(case, {})
                center = int(row["slice_index_zero_based"])
                value = float(row["mask_area_mm2"])
                if center in case_area or not np.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid mask area for {case} at index {center}.")
                case_area[center] = value

        expected = {case for case, row in cases.items() if row["partition"] == partition}
        if area.keys() != expected or any(set(values) != set(range(VOLUME_SHAPE[2])) for values in area.values()):
            raise ValueError(f"Incomplete axial index for {partition}.")
        partitions[partition] = [
            (raw / cases[case]["flair"], [area[case][i] >= MASK_AREA_MM2 for i in range(VOLUME_SHAPE[2])])
            for case in sorted(expected)
        ]
    return partitions


@torch.no_grad()
def extract_partition(model, studies, device, name, seed, per_class):
    random = np.random.default_rng(seed)
    features, labels = [], []

    def load(study):
        path, targets = study
        return prepare_flair(nib.load(path)), np.asarray(targets, dtype=np.float32)

    with ThreadPoolExecutor(max_workers=4) as pool, tqdm(
        total=len(studies), desc=f"{name.capitalize()} feature extraction", unit="study", dynamic_ncols=True,
    ) as progress:
        for start in range(0, len(studies), 12):
            for volume, targets in pool.map(load, studies[start:start + 12]):
                selected = np.arange(len(targets))
                if name == "train":
                    groups = [np.flatnonzero(targets == value) for value in (0, 1)]
                    selected = np.sort(np.concatenate([
                        random.choice(group, min(len(group), per_class), replace=False) for group in groups
                    ]))
                centers = torch.as_tensor(selected, device=device)
                for inputs in axial_batches(volume.to(device), centers, batch_size=ENCODER_BATCH_SIZE):
                    with torch.autocast(device.type, enabled=device.type == "cuda"):
                        extracted = model.extract_features(inputs.contiguous(memory_format=torch.channels_last))
                    features.append(extracted.float().cpu())
                labels.append(torch.from_numpy(targets[selected]))
                progress.update()
    return torch.cat(features), torch.cat(labels)


@torch.no_grad()
def probabilities(model, features, device, description):
    model.eval()
    scores = []
    with tqdm(total=len(features), desc=description, unit="slice", leave=False, dynamic_ncols=True) as progress:
        for batch in features.split(1024):
            scores.append(model.classifier(batch.to(device)).sigmoid().flatten().cpu())
            progress.update(len(batch))
    return torch.cat(scores).numpy()


def metrics(labels, scores, threshold):
    negative, false_positive, false_negative, positive = confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel()
    return {
        "slices": int(len(labels)),
        "positive_slices": int(labels.sum()),
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "sensitivity": float(positive / (positive + false_negative)),
        "specificity": float(negative / (negative + false_positive)),
    }


def train(args, deadline):
    started = deadline - args.max_hours * 3600
    torch.manual_seed(SEED)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    partitions = read_inputs(args.index, args.raw)
    patient_counts = {name: len(studies) for name, studies in partitions.items()}
    settings = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "encoder_batch_size": ENCODER_BATCH_SIZE,
        "optimizer": "AdamW",
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "loss": "BCEWithLogitsLoss",
        "max_slices_per_class_per_patient": args.per_class,
        "seed": SEED,
    }
    print(f"ResNet34 FLAIR classifier head | frozen ImageNet V1 backbone | device: {device}", flush=True)
    print(f"Patients: {patient_counts} | label area: >= {MASK_AREA_MM2} mm²", flush=True)
    print(f"Run settings: {json.dumps(settings)}", flush=True)
    print(f"Wall-clock limit: {args.max_hours:g} hours, including preparation, evaluation, and saving.", flush=True)
    print("Single run with fixed settings. Validation average precision selects the best epoch.", flush=True)
    model = BaselineResNet34(pretrained=True, freeze_backbone=True, dropout_p=args.dropout).eval()
    model.to(device, memory_format=torch.channels_last)
    train_features, train_labels = extract_partition(model, partitions["train"], device, "train", SEED, args.per_class)
    validation_started = monotonic()
    val_features, val_labels = extract_partition(model, partitions["validation"], device, "validation", SEED, args.per_class)
    validation_seconds = monotonic() - validation_started
    test_estimate = validation_seconds * patient_counts["test"] / patient_counts["validation"]
    finalization_reserve = 1.5 * test_estimate + 30
    epoch_deadline = deadline - finalization_reserve
    print(f"Reserved {finalization_reserve:.0f}s for held-out evaluation and saving, based on validation throughput.", flush=True)
    if monotonic() >= epoch_deadline:
        raise TimeoutError("Insufficient budget after feature extraction to train and finalize a checkpoint.")
    loader = DataLoader(TensorDataset(train_features, train_labels), batch_size=args.batch_size, shuffle=True, drop_last=True)
    if not len(loader):
        raise ValueError(f"Batch size {args.batch_size} exceeds the {len(train_labels)} sampled training slices.")
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    best_average_precision = -1.0
    epoch_history = []
    stopped_for_budget = False
    with tqdm(total=args.epochs, desc="Training", unit="epoch", dynamic_ncols=True) as epochs:
        for epoch in range(1, args.epochs + 1):
            model.classifier.train()
            loss_sum = 0.0
            with tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", unit="batch", leave=False, dynamic_ncols=True) as batches:
                for step, (features, labels) in enumerate(batches, start=1):
                    if monotonic() >= epoch_deadline:
                        stopped_for_budget = True
                        break
                    optimizer.zero_grad(set_to_none=True)
                    logits = model.classifier(features.to(device)).flatten()
                    loss = criterion(logits, labels.to(device))
                    loss.backward()
                    optimizer.step()
                    loss_sum += loss.item()
                    batches.set_postfix(loss=f"{loss_sum / step:.4f}", refresh=False)
            if stopped_for_budget:
                if not epoch_history:
                    raise TimeoutError("The time budget did not allow a complete training epoch.")
                tqdm.write("Training time reserved for evaluation reached. Using the best completed epoch.")
                break
            train_loss = loss_sum / len(loader)
            scores = probabilities(model, val_features, device, f"Epoch {epoch}/{args.epochs} validation")
            average_precision = float(average_precision_score(val_labels.numpy(), scores))
            epoch_history.append({"epoch": epoch, "train_loss": train_loss, "validation_average_precision": average_precision})
            if average_precision > best_average_precision:
                best_average_precision = average_precision
                best_epoch = epoch
                best_head = {key: value.detach().cpu().clone() for key, value in model.classifier.state_dict().items()}
            tqdm.write(f"Epoch {epoch}/{args.epochs} | train loss {train_loss:.4f} | validation AP {average_precision:.4f} | best epoch {best_epoch}")
            epochs.set_postfix(best_epoch=best_epoch, best_ap=f"{best_average_precision:.4f}", refresh=False)
            epochs.update()

    model.classifier.load_state_dict(best_head)
    scores = probabilities(model, val_features, device, "Selecting validation threshold")
    fpr, tpr, thresholds = roc_curve(val_labels.numpy(), scores)
    threshold = float(thresholds[1 + np.argmax((tpr - fpr)[1:])])
    validation = metrics(val_labels.numpy(), scores, threshold)
    test_features, test_labels = extract_partition(model, partitions["test"], device, "test", SEED, args.per_class)
    test_scores = probabilities(model, test_features, device, "Scoring held-out slices")
    report = {
        "architecture": "BaselineResNet34", "backbone": "frozen ImageNet V1", "epoch": best_epoch, "seed": SEED,
        "preprocessing": PREPROCESSING, "label_area_mm2": MASK_AREA_MM2, "threshold": threshold,
        "patient_counts": patient_counts, "hyperparameters": settings, "epoch_history": epoch_history,
        "training_slices": len(train_labels), "training_slices_per_class_per_patient_max": args.per_class,
        "manifest_sha256": hashlib.sha256((args.index / "patients.csv").read_bytes()).hexdigest(),
        "validation": validation, "test": metrics(test_labels.numpy(), test_scores, threshold),
        "time_budget": {
            "limit_seconds": args.max_hours * 3600,
            "seconds_before_saving": round(monotonic() - started, 2),
            "finalization_reserve_seconds": round(finalization_reserve, 2),
            "stopped_before_requested_epochs": stopped_for_budget,
        },
    }
    if device.type == "cuda":
        report["cuda_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved(device) / 1024**2, 1)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "test_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("patient_id", "slice_index_zero_based", "label", "score"))
        writer.writerows(
            (path.parent.name, i, int(label), float(score))
            for (path, i), label, score in zip(
                ((path, i) for path, labels in partitions["test"] for i in range(len(labels))), test_labels, test_scores
            )
        )
    temporary = args.output / "model.tmp"
    torch.save({"model_state_dict": model.cpu().state_dict(), "dropout": args.dropout, **report}, temporary)
    report["time_budget"]["elapsed_seconds"] = round(monotonic() - started, 2)
    metrics_path = args.output / "metrics.tmp"
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    metrics_path.replace(args.output / "metrics.json")
    temporary.replace(args.output / "model.pt")
    print(json.dumps(report, indent=2), flush=True)
