"""Contract for advancing the world state."""

from typing import Protocol, TypeVar

StateT = TypeVar("StateT")
ActionT = TypeVar("ActionT", contravariant=True)
RandomT = TypeVar("RandomT", contravariant=True)


class Rules(Protocol[StateT, ActionT, RandomT]):
    """Produce a successor from state, action, and caller-owned randomness."""

    def __call__(self, state: StateT, action: ActionT, rng: RandomT, /) -> StateT:
        """Apply the rules for one transition."""
        ...
