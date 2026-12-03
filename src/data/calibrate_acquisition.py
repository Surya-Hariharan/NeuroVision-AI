"""Calibrate the acquisition estimate and validate input checks on the BraTS cohort. Called from notebook 01.

1. Measure directional sharpness for every sequence of every patient (no labels used).
2. Blur sharp training scans along a known axis with known slice thickness, fit the median
   sharpness ratio for each thickness on half of them, and test recovery on the other half.
3. Test candidate orientation checks on every patient and on mirrored and axis-swapped copies.
   A check is enabled only if it passes at least 99% of real studies and fails at least 95% of
   corrupted copies.
4. Write `configs/acquisition_calibration.json` (used by the web app) and
   `artifacts/dataset_split/acquisition.csv` (used for reporting by acquisition group).
"""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from src.data.acquisition import (AXES, CALIBRATION_PATH, acquisition_group, brain_core, directional_sharpness,
                                  estimate_thickness, simulate_thickness)
from src.data.build_lesion_cache import load_raw_case
from src.lesion import SEQUENCES, orientation_metrics


# Reaches well past the thickest scans in the cohort, so estimates do not pile up at the upper end.
THICKNESS_GRID = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0)
SHARP_PER_SEQUENCE = 6
RULE_PASS, RULE_REJECT = 0.99, 0.95


def measure(raw, row):
    volumes, _ = load_raw_case(raw, row)
    foreground = volumes.ne(0).any(0)
    core = brain_core(foreground)
    record = {"patient_id": row["patient_id"], "partition": row["partition"],
              "brain_ml": float(foreground.sum()) / 1000}
    for name, volume in zip(SEQUENCES, volumes):
        sharpness = directional_sharpness(volume, core)
        for axis, value in zip(AXES, sharpness):
            record[f"{name}_sharpness_{axis}"] = float(value)
    # Orientation metrics on the true study and on corrupted copies (no labels involved).
    for variant, mask in (("true", foreground), ("flip_si", foreground.flip(0)),
                          ("flip_ap", foreground.flip(1)), ("swap_ap_lr", foreground.transpose(1, 2))):
        for key, value in orientation_metrics(mask).items():
            record[f"{variant}_{key}"] = value
    return record


def calibrate_case(raw, row, sequence):
    volumes, _ = load_raw_case(raw, row)
    foreground = volumes.ne(0).any(0)
    core = brain_core(foreground)
    volume = volumes[SEQUENCES.index(sequence)]
    rows = []
    for axis in range(3):
        for thickness in THICKNESS_GRID:
            sharpness = directional_sharpness(simulate_thickness(volume, axis, thickness, foreground), core)
            rows.append({"patient_id": row["patient_id"], "sequence": sequence, "axis": axis,
                         "thickness_mm": thickness, "ratio": float(sharpness[axis]),
                         "recovered_axis": int(sharpness.argmin())})
    return rows


ROOT = Path(__file__).resolve().parents[2]


def calibrate(manifest=ROOT / "artifacts/dataset_split/patients.csv", raw=ROOT / "data/raw/brats2021", workers=6):
    """Run all four steps. Returns the calibration and the per-patient acquisition table."""
    torch.set_num_threads(2)
    raw = Path(raw)
    with open(manifest, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    with ThreadPoolExecutor(workers) as pool:
        records = list(tqdm(pool.map(lambda row: measure(raw, row), rows), total=len(rows),
                            desc="Measuring studies", unit="study", mininterval=5))
    table = pd.DataFrame(records)

    # Sharp training scans: the highest minimum-axis ratio for each sequence.
    train = table[table.partition.eq("train")]
    picks = []
    for name in SEQUENCES:
        ratio = train[[f"{name}_sharpness_{axis}" for axis in AXES]].min(axis=1)
        for patient in train.loc[ratio.nlargest(SHARP_PER_SEQUENCE).index, "patient_id"]:
            picks.append((patient, name))
    by_id = {row["patient_id"]: row for row in rows}
    with ThreadPoolExecutor(workers) as pool:
        simulated = pd.DataFrame([item for chunk in tqdm(
            pool.map(lambda pick: calibrate_case(raw, by_id[pick[0]], pick[1]), picks),
            total=len(picks), desc="Simulating thick slices", unit="scan") for item in chunk])
    # Fit on alternate scans, evaluate on the rest.
    order = {pick: index for index, pick in enumerate(picks)}
    simulated["fold"] = [order[(patient, sequence)] % 2
                         for patient, sequence in zip(simulated.patient_id, simulated.sequence)]
    fit, held = simulated[simulated.fold.eq(0)], simulated[simulated.fold.eq(1)]
    curves = {AXES[axis]: [float(fit[(fit.axis == axis) & (fit.thickness_mm == t)].ratio.median())
                           for t in THICKNESS_GRID] for axis in range(3)}
    calibration = {"thickness_mm": list(THICKNESS_GRID), "curves": curves}
    held = held.assign(estimated_mm=[estimate_thickness(r, a, calibration)
                                     for r, a in zip(held.ratio, held.axis)],
                       axis_recovered=held.recovered_axis.eq(held.axis))
    recovery = held.groupby("thickness_mm").axis_recovered.mean()
    error = held.assign(abs_error=(held.estimated_mm - held.thickness_mm).abs()).groupby("thickness_mm").abs_error.median()
    # "Thick" starts at the smallest simulated thickness whose axis is recovered at least 90% of the time.
    reliable = [t for t in THICKNESS_GRID if t >= 2 and all(recovery[u] >= 0.9 for u in THICKNESS_GRID if u >= t)]
    calibration["thick_threshold_mm"] = float(min(reliable)) if reliable else float(THICKNESS_GRID[-1])
    calibration["held_out_axis_recovery"] = {str(t): round(float(v), 3) for t, v in recovery.items()}
    calibration["held_out_median_abs_error_mm"] = {str(t): round(float(v), 2) for t, v in error.items()}
    calibration["calibration_scans"] = [f"{patient}:{sequence}" for patient, sequence in picks]

    # Per-scan acquisition estimates for every patient.
    for name in SEQUENCES:
        values = table[[f"{name}_sharpness_{axis}" for axis in AXES]].to_numpy()
        axes, ratios = values.argmin(1), values.min(1)
        thickness = [estimate_thickness(r, a, calibration) for r, a in zip(ratios, axes)]
        table[f"{name}_acq_axis"] = [AXES[a] for a in axes]
        table[f"{name}_acq_ratio"] = ratios.round(4)
        table[f"{name}_thickness_mm"] = np.round(thickness, 2)
        table[f"{name}_acquisition"] = [acquisition_group({"axis": AXES[a], "thick": t >= calibration["thick_threshold_mm"]})
                                        for a, t in zip(axes, thickness)]
    train = table[table.partition.eq("train")]
    calibration["training_max_thickness_mm"] = {
        name: float(train[f"{name}_thickness_mm"].quantile(0.99)) for name in SEQUENCES}

    # Orientation and preparation checks, accepted only if they separate real from corrupted studies.
    rules = {}
    for rule in ("anterior_posterior_longest", "superior_mass"):
        passed = float(table[f"true_{rule}"].mean())
        rejected = {variant: float(1 - table[f"{variant}_{rule}"].mean())
                    for variant in ("flip_si", "flip_ap", "swap_ap_lr")}
        relevant = {"anterior_posterior_longest": ["swap_ap_lr"], "superior_mass": ["flip_si"]}[rule]
        enabled = passed >= RULE_PASS and all(rejected[v] >= RULE_REJECT for v in relevant)
        rules[rule] = {"enabled": enabled, "real_pass_rate": round(passed, 4),
                       "corrupted_reject_rate": {k: round(v, 4) for k, v in rejected.items()}}
    calibration["orientation_rules"] = rules
    calibration["brain_ml_range"] = [float(train.brain_ml.min()), float(train.brain_ml.max())]
    calibration["touches_in_plane_border"] = int(table.true_touches_in_plane_border.sum())

    CALIBRATION_PATH.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
    keep = ["patient_id", "partition", "brain_ml"] + [c for c in table if "_acq" in c or "_thickness_mm" in c
                                                      or c.endswith("_acquisition")]
    table[keep].to_csv(Path(manifest).with_name("acquisition.csv"), index=False)
    simulated.to_csv(Path(manifest).with_name("acquisition_simulation.csv"), index=False)
    return calibration, table[keep]
