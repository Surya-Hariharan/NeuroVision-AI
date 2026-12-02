"""Measure the BraTS slice-index shortcut using the generated plane indexes."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


PLANES = ("axial", "coronal", "sagittal")


def label_counts(path, area_threshold):
    counts = defaultdict(Counter)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            index = int(row["slice_index_zero_based"])
            positive = float(row["mask_area_mm2"]) >= area_threshold
            counts[index][positive] += 1
    return counts


def score_plane(index_dir, plane, area_threshold):
    train = label_counts(index_dir / "train" / f"{plane}.csv.gz", area_threshold)
    validation = label_counts(index_dir / "validation" / f"{plane}.csv.gz", area_threshold)
    ranked = defaultdict(Counter)
    for index, counts in validation.items():
        train_counts = train[index]
        rate = train_counts[True] / sum(train_counts.values())
        ranked[rate].update(counts)

    positives = sum(counts[True] for counts in ranked.values())
    negatives = sum(counts[False] for counts in ranked.values())
    if not positives or not negatives:
        raise ValueError(f"{plane}: validation requires examples of both labels")

    correctly_ordered_pairs = 0.0
    found_positives = found_negatives = 0
    average_precision = 0.0
    for score in sorted(ranked, reverse=True):
        counts = ranked[score]
        found_positives += counts[True]
        found_negatives += counts[False]
        precision = found_positives / (found_positives + found_negatives)
        average_precision += (counts[True] / positives) * precision
        lower_negatives = negatives - found_negatives
        correctly_ordered_pairs += counts[True] * (lower_negatives + counts[False] / 2)

    return {
        "train_positive_slices": sum(counts[True] for counts in train.values()),
        "validation_slices": positives + negatives,
        "validation_positive_slices": positives,
        "validation_prevalence": positives / (positives + negatives),
        "validation_auroc": correctly_ordered_pairs / (positives * negatives),
        "validation_average_precision": average_precision,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index_dir", type=Path)
    parser.add_argument("--area-mm2", type=float, default=576.0)
    args = parser.parse_args()
    if not 0 < args.area_mm2 < float("inf"):
        parser.error("--area-mm2 must be a finite positive number")
    scores = {plane: score_plane(args.index_dir, plane, args.area_mm2) for plane in PLANES}
    print(json.dumps({"area_threshold_mm2": args.area_mm2, "planes": scores}, indent=2))
