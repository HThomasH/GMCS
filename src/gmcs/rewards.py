"""Contract for assigning a reward to a world-state transition."""

from typing import Protocol, TypeVar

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
