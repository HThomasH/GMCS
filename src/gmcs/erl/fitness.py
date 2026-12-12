"""Outcome metrics for paired candidate comparisons and fixed suites."""

from collections.abc import Mapping, Sequence
from statistics import fmean

from gmcs.erl.collection import Policy, Trial, collect
from gmcs.erl.population import Candidate
from gmcs.training import Task


def evaluate(
    task: Task, candidates: Sequence[Candidate], split: str, trials: Sequence[Trial],
    opponents: Mapping[str, Policy], workers: int,
) -> dict[str, dict]:
    """Score the same fixtures for each candidate without retaining any experience."""
    scores = {}
    for item in candidates:
        results = collect(
            task, item.model, item.version, split, trials, opponents, workers=workers,
        )
        by_opponent: dict[str, list[float]] = {}
        for trial, result in zip(trials, results, strict=True):
            by_opponent.setdefault(trial.opponent, []).append(result.fitness)
        scores[item.version] = {
            "mean": fmean(result.fitness for result in results),
            "by_opponent": {key: fmean(values) for key, values in by_opponent.items()},
            "steps": sum(result.steps for result in results),
            "episodes": len(results),
        }
    return scores
