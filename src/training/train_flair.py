"""Run axial FLAIR ResNet34 training under a wall-clock budget."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic


PROCESS_STARTED = monotonic()
MAX_HOURS = 10
DEADLINE_ENV = "NEUROVISION_TRAINING_DEADLINE"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/brats2021"))
    parser.add_argument("--index", type=Path, default=Path("artifacts/dataset_split"))
    parser.add_argument("--output", type=Path, default=Path("results/flair_resnet34"))
    parser.add_argument("--device", help="Device override (automatically uses CUDA when available)")
    parser.add_argument("--per-class", type=int, default=16, help="Maximum training slices per class per study")
    parser.add_argument("--epochs", type=int, default=10, help="Number of classifier head training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Classifier head training batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="AdamW learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--dropout", type=float, default=0.2, help="Classifier head dropout probability")
    parser.add_argument("--max-hours", type=float, default=MAX_HOURS, help="Whole-run wall-clock limit, capped at 10 hours")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.per_class < 1 or args.batch_size < 2:
        parser.error("Epochs and per-class samples must be positive. Batch size must be at least 2.")
    if not (0 < args.learning_rate < float("inf") and 0 <= args.weight_decay < float("inf") and 0 <= args.dropout < 1):
        parser.error("Use a finite positive learning rate, finite nonnegative weight decay, and dropout in [0, 1).")
    if not 0 < args.max_hours <= MAX_HOURS:
        parser.error("The wall-clock budget must be greater than zero and at most 10 hours.")
    if (args.output / "model.pt").exists():
        parser.error("Choose a new output directory to preserve the existing checkpoint.")
    deadline = os.environ.get(DEADLINE_ENV)
    if deadline is not None:
        from src.training.flair_trainer import train

        train(args, float(deadline))
        return 0

    seconds = args.max_hours * 3600
    started = PROCESS_STARTED if argv is None else monotonic()
    options = sys.argv[1:] if argv is None else argv
    try:
        result = subprocess.run(
            [sys.executable, "-u", "-m", "src.training.train_flair", *options],
            env={**os.environ, DEADLINE_ENV: str(started + seconds)},
            timeout=max(0, started + seconds - monotonic()),
        )
    except subprocess.TimeoutExpired:
        print(f"Training worker terminated at the {args.max_hours:g}-hour wall-clock limit.", file=sys.stderr)
        return 124
    print(f"Training worker wall time: {monotonic() - started:.1f}s (limit {seconds:g}s).", flush=True)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
