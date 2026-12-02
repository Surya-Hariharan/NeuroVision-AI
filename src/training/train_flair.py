"""Train one axial FLAIR ResNet34 head and evaluate complete held-out studies."""

import argparse
import csv
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.flair import MASK_AREA_MM2, PREPROCESSING, VOLUME_SHAPE, axial_batches, prepare_flair
from src.models.resnet_baseline import BaselineResNet34


PARTITIONS = ("train", "validation", "test")
DROPOUT = 0.2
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

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(studies), 12):
            for volume, targets in pool.map(load, studies[start:start + 12]):
                selected = np.arange(len(targets))
                if name == "train":
                    groups = [np.flatnonzero(targets == value) for value in (0, 1)]
                    selected = np.sort(np.concatenate([
                        random.choice(group, min(len(group), per_class), replace=False) for group in groups
                    ]))
                centers = torch.as_tensor(selected, device=device)
                for inputs in axial_batches(volume.to(device), centers, batch_size=64):
                    with torch.autocast(device.type, enabled=device.type == "cuda"):
                        extracted = model.extract_features(inputs.contiguous(memory_format=torch.channels_last))
                    features.append(extracted.float().cpu())
                labels.append(torch.from_numpy(targets[selected]))
            print(f"{name}: embedded {min(start + 12, len(studies))}/{len(studies)} studies", flush=True)
    return torch.cat(features), torch.cat(labels)


@torch.no_grad()
def probabilities(model, features, device):
    model.eval()
    return torch.cat([model.classifier(x.to(device)).sigmoid().flatten().cpu() for x in features.split(1024)]).numpy()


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


def train(args):
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    partitions = read_inputs(args.index, args.raw)
    model = BaselineResNet34(pretrained=True, freeze_backbone=True, dropout_p=DROPOUT).eval()
    model.to(device, memory_format=torch.channels_last)
    train_features, train_labels = extract_partition(model, partitions["train"], device, "train", SEED, args.per_class)
    val_features, val_labels = extract_partition(model, partitions["validation"], device, "validation", SEED, args.per_class)
    loader = DataLoader(TensorDataset(train_features, train_labels), batch_size=128, shuffle=True, drop_last=True)
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    best_average_precision = -1.0
    for epoch in range(1, args.epochs + 1):
        model.classifier.train()
        loss_sum = 0.0
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model.classifier(features.to(device)).flatten()
            loss = criterion(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        scores = probabilities(model, val_features, device)
        average_precision = average_precision_score(val_labels.numpy(), scores)
        print(f"epoch {epoch}: loss={loss_sum / len(loader):.4f}, validation AP={average_precision:.4f}", flush=True)
        if average_precision > best_average_precision:
            best_average_precision = average_precision
            best_epoch = epoch
            best_head = {key: value.detach().cpu().clone() for key, value in model.classifier.state_dict().items()}

    model.classifier.load_state_dict(best_head)
    scores = probabilities(model, val_features, device)
    fpr, tpr, thresholds = roc_curve(val_labels.numpy(), scores)
    threshold = float(thresholds[1 + np.argmax((tpr - fpr)[1:])])
    validation = metrics(val_labels.numpy(), scores, threshold)
    test_features, test_labels = extract_partition(model, partitions["test"], device, "test", SEED, args.per_class)
    test_scores = probabilities(model, test_features, device)
    report = {
        "architecture": "BaselineResNet34", "backbone": "frozen ImageNet V1", "epoch": best_epoch, "seed": SEED,
        "preprocessing": PREPROCESSING, "label_area_mm2": MASK_AREA_MM2, "threshold": threshold,
        "patient_counts": {name: len(studies) for name, studies in partitions.items()},
        "training_slices": len(train_labels), "training_slices_per_class_per_patient_max": args.per_class,
        "manifest_sha256": hashlib.sha256((args.index / "patients.csv").read_bytes()).hexdigest(),
        "validation": validation, "test": metrics(test_labels.numpy(), test_scores, threshold),
    }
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
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary = args.output / "model.tmp"
    torch.save({"model_state_dict": model.cpu().state_dict(), "dropout": DROPOUT, **report}, temporary)
    temporary.replace(args.output / "model.pt")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/brats2021"))
    parser.add_argument("--index", type=Path, default=Path("artifacts/dataset_split"))
    parser.add_argument("--output", type=Path, default=Path("results/flair_resnet34"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--per-class", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1 or args.per_class < 1 or (args.output / "model.pt").exists():
        parser.error("Provide positive training settings and a new output path.")
    train(args)
