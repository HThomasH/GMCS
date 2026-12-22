"""Bounded imitation-only diagnostic. Run once for each predeclared root seed."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from gmcs.individual.imitation import fit, prepare

ROOT = Path("runs/individual-rev11-imitation-audit")
CONFIG = Path("configs/individual_rev11_imitation.yaml")
PAIRS = 6
EPOCHS = 3
BATCH_SIZE = 256
LEARNING_RATE = 0.003


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(42, 43, 44))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    seed = args.seed
    output = args.output / f"seed-{seed}"
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    dataset = prepare(args.config, output / "demos", pairs=PAIRS, seed=seed)
    collected = perf_counter()
    print(f"Seed {seed}: collected {2 * PAIRS} games in {collected - started:.1f} s", flush=True)
    fit(args.config, dataset, output / "warm", seed=seed, epochs=EPOCHS,
        batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE)
    completed = perf_counter()
    record = {
        "root_seed": seed, "pairs": PAIRS, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE, "demo_seconds": collected - started,
        "fit_seconds": completed - collected, "torch_threads": torch.get_num_threads(),
    }
    (output / "timing.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Seed {seed}: saved the post-imitation checkpoint in {completed - collected:.1f} s")


if __name__ == "__main__":
    main()
