"""Initialize and rank a population of versioned actor-critic models."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from random import Random
from typing import Generic, TypeVar

from gmcs.erl.model import ActorCritic

Model = TypeVar("Model")


@dataclass(frozen=True, slots=True)
class Candidate(Generic[Model]):
    """A single policy or a roster and its stable identifier within the experiment."""

    version: str
    model: Model


def initialize(
    size: int, inputs: int, actions: int, hidden: int, seed: int, device: str,
) -> tuple[Candidate, ...]:
    """Create independently seeded models on the requested device."""
    if type(size) is not int or size < 1:
        raise ValueError("Population size must be a positive integer")
    rng = Random(seed)
    return tuple(
        Candidate(f"init-{i}", ActorCritic(inputs, actions, hidden, rng.getrandbits(63)).to(device))
        for i in range(size)
    )


def rank(
    population: Sequence[Candidate], fitness: Mapping[str, float],
) -> tuple[Candidate, ...]:
    """Sort by descending fitness and break ties lexically by version."""
    versions = {candidate.version for candidate in population}
    if len(versions) != len(population):
        raise ValueError("Population versions must be unique")
    if versions != fitness.keys():
        raise ValueError("Fitness must contain exactly the population versions")
    if any(not isfinite(score) for score in fitness.values()):
        raise ValueError("Fitness scores must be finite")
    return tuple(sorted(population, key=lambda item: (-fitness[item.version], item.version)))
