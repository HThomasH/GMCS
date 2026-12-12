"""Replaceable training rewards computed from world-state transitions."""

from dataclasses import dataclass
from typing import Protocol, TypeVar

from gmcs.game_state import GameState
from gmcs.scoring import EpisodeScoring

StateT = TypeVar("StateT", contravariant=True)
ActionT = TypeVar("ActionT", contravariant=True)
RewardT = TypeVar("RewardT", covariant=True)


class Reward(Protocol[StateT, ActionT, RewardT]):
    """Map a transition to a reward supplied by the application."""

    def __call__(
        self, previous: StateT, action: ActionT, successor: StateT, /
    ) -> RewardT:
        """Compute the reward for the transition."""
        ...


@dataclass(frozen=True, slots=True)
class ScoreDeltaReward:
    """Give each team the change in its normalized score over the step."""

    scoring: EpisodeScoring

    def __call__(
        self, previous: GameState, action: object, successor: GameState, /
    ) -> dict[int, float]:
        before = self.scoring.scores(previous)
        after = self.scoring.scores(successor)
        return {team_id: score - before[team_id] for team_id, score in after.items()}
