"""Policy-facing observation values and the generic observation contract."""

from dataclasses import dataclass, field, replace
from typing import Protocol, TypeVar

from gmcs.actions import Direction
from gmcs.goals import Goal

StateT = TypeVar("StateT", contravariant=True)
PerspectiveT = TypeVar("PerspectiveT", contravariant=True)
ObservationT = TypeVar("ObservationT", covariant=True)


class Observer(Protocol[StateT, PerspectiveT, ObservationT]):
    """Expose the view authorized for an individual or group perspective."""

    def __call__(self, state: StateT, perspective: PerspectiveT, /) -> ObservationT:
        """Build the observation that the perspective is allowed to see."""
        ...


@dataclass(frozen=True, slots=True)
class TerrainView:
    """Public terrain codes and starting anchors."""

    size: int
    cells: bytes = field(repr=False)
    starts: tuple[tuple[int, int], tuple[int, int]]


@dataclass(frozen=True, slots=True)
class Contact:
    """Public values from one sighting of another unit."""

    unit_id: int
    team_id: int
    unit_type: str
    position: tuple[int, int]
    orientation: float
    health: float


@dataclass(frozen=True, slots=True)
class OwnUnitView(Contact):
    """The observer's complete dynamic state."""

    attack_cooldown: float
    movement_cooldown: float
    lifecycle: str


@dataclass(frozen=True, slots=True)
class UnitSpecView:
    """Static specifications for the observer's own unit type."""

    health: float
    damage: float
    attack_frequency: float
    interaction_range: float
    vision_range: float
    field_of_view: float
    movement_speed: float
    point_value: int


@dataclass(frozen=True, slots=True)
class ContactMemory:
    """The most recent sighting and whether it is from the current tick."""

    contact: Contact
    observed_tick: int
    current: bool

    @property
    def current_contact(self) -> Contact | None:
        """Return the sighting only if it describes the current tick."""
        return self.contact if self.current else None


@dataclass(frozen=True, slots=True)
class UnitReport:
    """A unit's authorized view, including its individually addressed assignments."""

    tick: int
    terrain: TerrainView
    own_unit: OwnUnitView
    own_spec: UnitSpecView
    visible_cells: bytes = field(repr=False)
    contacts: tuple[ContactMemory, ...]
    initial_opponent_composition: tuple[tuple[str, int], ...]
    goal: Goal | None = None
    parameters: tuple[tuple[str, bool | int | float | str], ...] = ()
    deployment: tuple[int, int] | None = None
    incoming_fire_direction: Direction | None = None

    def detached(self) -> "UnitReport":
        """Copy every nested record. The remaining values are immutable, so they are shared."""
        return replace(
            self, terrain=replace(self.terrain), own_unit=replace(self.own_unit),
            own_spec=replace(self.own_spec),
            contacts=tuple(
                ContactMemory(replace(memory.contact), memory.observed_tick, memory.current)
                for memory in self.contacts
            ),
            goal=None if self.goal is None else replace(self.goal),
        )
