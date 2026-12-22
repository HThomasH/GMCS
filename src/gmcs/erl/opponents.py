"""Frozen opponent rosters and paired trial schedules for protocol version 1."""

from collections.abc import Callable, Mapping, Sequence
from enum import IntEnum
from typing import TypeVar

import numpy as np

from gmcs.erl.collection import Trial
from gmcs.erl.config import Settings
from gmcs.erl.population import Candidate

Opponent = TypeVar("Opponent", bound=Callable)


class Stream(IntEnum):
    INITIAL = 0
    BREED = 1
    ALLOCATION = 2
    ROLLOUT = 3
    FITNESS = 4
    VALIDATION = 5
    TEST = 6
    DEMONSTRATION = 7


def derive(root: int, stream: Stream, generation: int = 0, index: int = 0) -> int:
    sequence = np.random.SeedSequence(root, spawn_key=(int(stream), generation, index))
    lo, hi = sequence.generate_state(2)
    # Reserve the upper three bits to keep phase seed spaces disjoint.
    return (int(stream) << 61) | ((int(hi) & 0x1FFFFFFF) << 32) | int(lo)


def fixed_pool(references: Mapping[str, Opponent]) -> dict[str, Opponent]:
    if not references or any(
        not isinstance(key, str) or not key or not callable(value)
        for key, value in references.items()
    ):
        raise ValueError("Provide at least one named reference policy")
    return {f"fixed/{key}": references[key] for key in sorted(references)}


def training_pool(
    fixed: Mapping[str, Opponent], current: Sequence[Candidate], history: Sequence[Candidate],
    *, bind=lambda model: model.choose,
) -> dict[str, Opponent]:
    """Bind immutable policy versions. The trainer updates only private copies."""
    return {
        **fixed,
        **{f"current/{item.version}": bind(item.model) for item in current},
        **{f"history/{item.version}": bind(item.model) for item in history},
    }


def schedule(
    settings: Settings, pool: Mapping[str, Opponent], stream: Stream, generation: int, count: int,
) -> tuple[Trial, ...]:
    """Sample a family by weight, then an opponent uniformly within that family."""
    weights = {
        "current": settings.current_weight,
        "history": settings.history_weight,
        "fixed": settings.fixed_weight,
    }
    groups = []
    probabilities = []
    for family, weight in weights.items():
        names = sorted(name for name in pool if name.startswith(f"{family}/"))
        if names and weight:
            groups.append(names)
            probabilities.append(weight)
    rng = np.random.Generator(np.random.PCG64(derive(settings.seed, stream, generation)))
    p = np.asarray(probabilities, dtype=np.float64)
    p /= p.max()
    p /= p.sum()
    trials = []
    for i in range(count):
        family = groups[int(rng.choice(len(groups), p=p))]
        opponent = family[int(rng.integers(len(family)))]
        trials.append(Trial(derive(settings.seed, stream, generation, i + 1), opponent))
    return tuple(trials)


def held_out(
    root: int, fixed: Mapping[str, Opponent], stream: Stream, count: int,
) -> tuple[Trial, ...]:
    """Keep the reference suite stable across generations and training ablations."""
    names = sorted(fixed)
    return tuple(
        Trial(derive(root, stream, index=i + 1), names[i % len(names)]) for i in range(count)
    )
