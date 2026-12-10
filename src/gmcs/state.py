"""Ownership contract for the authoritative world state."""

from typing import Protocol, TypeVar

StateT = TypeVar("StateT")


class StateStore(Protocol[StateT]):
    """Provide the current world state and accept a successor."""

    @property
    def current(self) -> StateT:
        """Return the authoritative state."""
        ...

    def replace(self, state: StateT, /) -> None:
        """Install the next authoritative state."""
        ...
