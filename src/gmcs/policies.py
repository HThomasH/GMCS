"""Contract for choosing an action from an observation."""

from typing import Protocol, TypeVar

ObservationT = TypeVar("ObservationT", contravariant=True)
RandomT = TypeVar("RandomT", contravariant=True)
ActionT = TypeVar("ActionT", covariant=True)


class Policy(Protocol[ObservationT, RandomT, ActionT]):
    """Make decisions using an observation and caller-owned randomness."""

    def __call__(self, observation: ObservationT, rng: RandomT, /) -> ActionT:
        """Select an action from the supplied observation."""
        ...
