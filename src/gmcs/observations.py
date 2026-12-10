"""Contract for producing a view of the world for a given perspective."""

from typing import Protocol, TypeVar

StateT = TypeVar("StateT", contravariant=True)
PerspectiveT = TypeVar("PerspectiveT", contravariant=True)
ObservationT = TypeVar("ObservationT", covariant=True)


class Observer(Protocol[StateT, PerspectiveT, ObservationT]):
    """Expose the view authorized for an individual or group perspective."""

    def __call__(self, state: StateT, perspective: PerspectiveT, /) -> ObservationT:
        """Build the observation that the perspective is allowed to see."""
        ...
