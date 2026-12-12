"""Versioned budgets and ablations for one integrated experiment."""

import math
from dataclasses import dataclass, fields
from pathlib import Path

from gmcs.yaml_io import load_yaml


@dataclass(frozen=True, slots=True)
class Settings:
    version: int = 1
    seed: int = 42
    generations: int = 8
    population_size: int = 6
    hidden: int = 16
    evolution: bool = True
    elite_count: int = 2
    mutation_rate: float = 0.2
    mutation_std: float = 0.05
    gradient_candidates: int = 2
    rollout_episodes: int = 8
    epochs: int = 4
    learning_rate: float = 0.02
    gamma: float = 0.9
    clip: float = 0.2
    fitness_episodes: int = 8
    validation_episodes: int = 16
    test_episodes: int = 64
    current_weight: float = 1.0
    history_weight: float = 1.0
    fixed_weight: float = 1.0
    history_size: int = 4
    workers: int = 1
    device: str = "cpu"

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type is int:
                minimum = 0 if field.name in {"seed", "gradient_candidates", "history_size"} else 1
                if type(value) is not int or value < minimum:
                    raise ValueError(f"{field.name} must be an integer >= {minimum}")
            elif field.type is float:
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"{field.name} must be finite and nonnegative")
        if self.version != 1 or self.seed >= 2**64:
            raise ValueError("Expected version 1 and an unsigned 64-bit seed")
        if type(self.evolution) is not bool or self.device not in ("cpu", "cuda"):
            raise ValueError("Expected a boolean evolution switch and cpu or cuda device")
        if max(self.elite_count, self.gradient_candidates) > self.population_size:
            raise ValueError("Elite and gradient budgets cannot exceed the population")
        if not self.learning_rate or not 0 < self.clip < 1:
            raise ValueError("Expected positive learning rate and clip in (0, 1)")
        if max(self.gamma, self.mutation_rate) > 1:
            raise ValueError("gamma and mutation_rate must be in [0, 1]")
        if not self.current_weight and not self.fixed_weight:
            raise ValueError("Generation one requires a current or fixed opponent")
        if not self.history_size and self.history_weight:
            raise ValueError("Historical sampling requires a nonzero history_size")


def load_settings(path: str | Path) -> Settings:
    data = load_yaml(path)
    if not isinstance(data, dict) or "version" not in data:
        raise ValueError("Expected a versioned ERL configuration")
    if unknown := data.keys() - {field.name for field in fields(Settings)}:
        raise ValueError(f"Unknown ERL settings: {unknown}")
    return Settings(**data)
