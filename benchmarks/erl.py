"""Measure Cue Duel learning and compare collection costs on the same fixtures."""

import argparse
import json
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

import torch

from gmcs.erl.benchmark import CueDuel, references
from gmcs.erl.checkpoint import restore
from gmcs.erl.collection import Trial, collect
from gmcs.erl.config import Settings
from gmcs.erl.model import ActorCritic
from gmcs.erl.opponents import fixed_pool


@torch.no_grad()
def accuracy(model: ActorCritic) -> float:
    """Exact probability of a correct sampled action under uniform binary cues."""
    device = next(model.parameters()).device
    features = torch.eye(2, device=device, dtype=torch.float32)
    logits, _ = model(features, torch.ones_like(features, dtype=torch.bool))
    return float(logits.softmax(dim=1).diag().mean())


def summarize(output: Path) -> dict:
    protocol = json.loads((output / "manifest.json").read_text(encoding="utf-8"))["protocol"]
    settings = Settings(**protocol["settings"])
    task = CueDuel()
    if protocol["task"] != task.name:
        raise ValueError("This benchmark requires a Cue Duel run")
    initial = restore(output / "generation-0.pt", protocol, settings, task)
    last = restore(output / f"generation-{settings.generations}.pt", protocol, settings, task)
    reports = [
        json.loads((output / f"generation-{i}.json").read_text(encoding="utf-8"))
        for i in range(1, settings.generations + 1)
    ]
    champion = last.population[0]
    trials = tuple(Trial(**trial) for trial in reports[-1]["trials"]["validation"])
    fixed = fixed_pool(references())

    def replay(workers: int):
        return collect(
            task, champion.model, champion.version, "validation", trials, fixed, workers=workers,
        )

    expected = replay(1)
    timings = {}
    for workers in (1, 2):
        durations = []
        for _ in range(5):
            start = perf_counter()
            results = replay(workers)
            durations.append(perf_counter() - start)
            if results != expected:
                raise RuntimeError("Parallel evaluation diverged from serial evaluation")
        timings[workers] = median(durations)
    baseline = [accuracy(item.model) for item in initial.population]
    return {
        "device": settings.device,
        "seconds": last.elapsed,
        "total_budget": {
            key: sum(report["budget"][key] for report in reports) for key in reports[0]["budget"]
        },
        "initial_mean_accuracy": fmean(baseline),
        "initial_best_accuracy": max(baseline),
        "champion_accuracy": accuracy(champion.model),
        "test_fitness": reports[-1]["test"]["mean"],
        "validation_median_seconds_by_workers": timings,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Completed Cue Duel run directory")
    args = parser.parse_args()
    print(json.dumps(summarize(args.output), indent=2))
