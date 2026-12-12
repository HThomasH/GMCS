"""Torch-free boundary for discrete two-player learning experiments."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Observation:
    features: tuple[float, ...]
    mask: tuple[bool, ...]


class Episode(Protocol):
    """A two-player episode with a private immutable view per player."""

    @property
    def done(self) -> bool: ...

    def observe(self, player: int) -> Observation:
        """Return the current view for player 0 (candidate) or 1 (opponent)."""
        ...

    def step(self, candidate: int, opponent: int) -> float:
        """Apply both actions together and return the candidate's reward."""
        ...

    @property
    def fitness(self) -> float:
        """Return the candidate's outcome after termination."""
        ...


class Task(Protocol):
    @property
    def name(self) -> str:
        """Return the versioned task identifier."""
        ...

    @property
    def inputs(self) -> int: ...

    @property
    def actions(self) -> int: ...

    def make(self, split: str, seed: int) -> Episode:
        """Create a fresh episode with randomness owned by that episode."""
        ...
