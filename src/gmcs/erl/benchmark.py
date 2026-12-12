"""A small synthetic benchmark for the evolutionary learning pipeline."""

from __future__ import annotations

import numpy as np

from gmcs.erl.collection import SPLITS, Policy
from gmcs.training import Observation

_ROUNDS = 8
_CUE_FEATURES = ((1.0, 0.0), (0.0, 1.0))


class _CueEpisode:
    def __init__(self, rng: np.random.Generator) -> None:
        self._cues = rng.integers(2, size=(_ROUNDS, 2))
        self._round = 0
        self._point_differential = 0

    @property
    def done(self) -> bool:
        return self._round == _ROUNDS

    def observe(self, player: int) -> Observation:
        if player not in (0, 1):
            raise ValueError("Cue Duel has two players, 0 and 1")
        if self.done:
            raise ValueError("The episode has ended")
        cue = self._cues[self._round, player]
        return Observation(_CUE_FEATURES[cue], (True, True))

    def step(self, candidate: int, opponent: int) -> float:
        if self.done:
            raise ValueError("The episode has ended")
        if candidate not in (0, 1) or opponent not in (0, 1):
            raise ValueError("Cue Duel actions are 0 and 1")
        candidate_cue, opponent_cue = self._cues[self._round]
        reward = int(candidate == candidate_cue) - int(opponent == opponent_cue)
        self._point_differential += reward
        self._round += 1
        return float(reward)

    @property
    def fitness(self) -> float:
        if not self.done:
            raise ValueError("Fitness is available after the episode ends")
        return self._point_differential / _ROUNDS


class CueDuel:
    """Each player scores a point by guessing its own private binary cue."""

    name = "cue-duel-v1"
    inputs = 2
    actions = 2

    def make(self, split: str, seed: int) -> _CueEpisode:
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split!r}")
        return _CueEpisode(np.random.Generator(np.random.PCG64(seed)))


def _uniform(observation: Observation, rng: np.random.Generator) -> int:
    available = tuple(index for index, legal in enumerate(observation.mask) if legal)
    return available[int(rng.integers(len(available)))]


def _always_zero(observation: Observation, rng: np.random.Generator) -> int:
    return 0


def references() -> dict[str, Policy]:
    """Return fixed random and constant opponents for Cue Duel."""
    return {"uniform": _uniform, "always-zero": _always_zero}
