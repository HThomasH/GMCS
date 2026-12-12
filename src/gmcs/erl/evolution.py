"""Evolve ranked actor-critic populations through elite selection and mutation."""

from collections.abc import Sequence
from copy import deepcopy
from math import isfinite
from random import Random

import torch

from gmcs.erl.population import Candidate


def breed(
    ranked: Sequence[Candidate],
    *,
    generation: int,
    elite_count: int,
    mutation_rate: float,
    mutation_std: float,
    seed: int,
) -> tuple[Candidate, ...]:
    """Keep the top elites and append independently mutated copies of elite parents."""
    if type(generation) is not int or generation < 0:
        raise ValueError("Generation must be a nonnegative integer")
    if type(elite_count) is not int or not 1 <= elite_count <= len(ranked):
        raise ValueError("Elite count must be between one and the population size")
    if not 0 <= mutation_rate <= 1:
        raise ValueError("Mutation rate must be between zero and one")
    if not isfinite(mutation_std) or mutation_std < 0:
        raise ValueError("Mutation standard deviation must be finite and nonnegative")
    versions = {candidate.version for candidate in ranked}
    if len(versions) != len(ranked):
        raise ValueError("Population versions must be unique")
    child_versions = tuple(f"gen-{generation}-{i}" for i in range(len(ranked) - elite_count))
    if versions.intersection(child_versions):
        raise ValueError("Child versions must be new to the population")

    elites = tuple(ranked[:elite_count])
    rng = Random(seed)
    noise_rng = torch.Generator(device="cpu").manual_seed(rng.getrandbits(63))
    children = []
    with torch.no_grad():
        for version in child_versions:
            model = deepcopy(rng.choice(elites).model)
            if mutation_rate and mutation_std:
                for parameter in model.parameters():
                    if not parameter.requires_grad:
                        continue
                    # Sampling on CPU also supports models on devices without local generators.
                    mask = torch.rand(parameter.shape, generator=noise_rng, device="cpu")
                    noise = torch.randn(
                        parameter.shape, generator=noise_rng, dtype=parameter.dtype, device="cpu",
                    )
                    delta = torch.where(mask < mutation_rate, noise * mutation_std, 0)
                    parameter.add_(delta.to(parameter.device))
            children.append(Candidate(version, model))
    return (*elites, *children)
