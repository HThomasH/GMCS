"""Static unit specifications and mutable per-unit state."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from gmcs.terrain import Cell


class StateValidationError(ValueError):
    """The unit configuration or game state violates the state specification."""


class UnitType(StrEnum):
    TANK = "tank"
    SHIP = "ship"
    DRONE = "drone"


class Lifecycle(StrEnum):
    ACTIVE = "active"
    DESTROYED = "destroyed"


def _quantity(name: str, value: float, lower: float, upper: float = float("inf")) -> None:
    if type(value) not in (int, float) or not lower <= value < float("inf") or value > upper:
        raise StateValidationError(f"{name} must be finite and in [{lower}, {upper}]")


@dataclass(frozen=True, slots=True)
class UnitSpec:
    """Statistics shared by every unit of a given type."""

    health: float
    damage: float
    attack_frequency: float
    interaction_range: float
    vision_range: float
    field_of_view: float
    movement_speed: float
    point_value: int

    def __post_init__(self) -> None:
        for name in (
            "health", "damage", "attack_frequency", "interaction_range",
            "vision_range", "movement_speed",
        ):
            _quantity(name, getattr(self, name), 0)
        _quantity("field_of_view", self.field_of_view, 0, 360)
        if self.health == 0 or self.attack_frequency == 0 or self.field_of_view == 0:
            raise StateValidationError(
                "Health, attack frequency and field of view must be positive"
            )
        if type(self.point_value) is not int or self.point_value < 0:
            raise StateValidationError("point_value must be a nonnegative integer")


def validate_specs(specs: Mapping[UnitType, UnitSpec]) -> None:
    if set(specs) != set(UnitType) or any(
        not isinstance(kind, UnitType) or not isinstance(spec, UnitSpec)
        for kind, spec in specs.items()
    ):
        raise StateValidationError("Provide one UnitSpec for each of tank, ship and drone")


def parse_specs(data: object) -> dict[UnitType, UnitSpec]:
    """Construct the unit catalog from YAML or JSON-compatible data."""
    if not isinstance(data, dict):
        raise StateValidationError("Unit specs must be a mapping")
    try:
        specs = {UnitType(kind): UnitSpec(**values) for kind, values in data.items()}
    except (TypeError, ValueError) as error:
        raise StateValidationError(f"Invalid unit specs: {error}") from error
    validate_specs(specs)
    return specs


def validate_composition(composition: Mapping[UnitType, int]) -> None:
    if any(
        not isinstance(kind, UnitType) or type(count) is not int or count < 0
        for kind, count in composition.items()
    ):
        raise StateValidationError("Composition requires unit types with nonnegative counts")
    if not any(composition.values()):
        raise StateValidationError("Each team must start with at least one unit")


@dataclass(slots=True)
class UnitState:
    """Current values owned by the game state for one unit."""

    unit_id: int
    team_id: int
    unit_type: UnitType
    position: Cell
    orientation: float
    health: float
    attack_cooldown: float = 0
    movement_cooldown: float = 0
    lifecycle: Lifecycle = Lifecycle.ACTIVE

    def validate(self, spec: UnitSpec) -> None:
        """Check dynamic fields against this unit type's specification."""
        for name in ("unit_id", "team_id"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise StateValidationError(f"{name} must be a nonnegative integer")
        if (
            not isinstance(self.position, tuple)
            or len(self.position) != 2
            or any(type(index) is not int for index in self.position)
        ):
            raise StateValidationError("position must be a pair of integer coordinates")
        _quantity("orientation", self.orientation, 0, 360)
        if self.orientation == 360:
            raise StateValidationError("orientation must be less than 360 degrees")
        _quantity("health", self.health, 0, spec.health)
        _quantity("attack_cooldown", self.attack_cooldown, 0)
        _quantity("movement_cooldown", self.movement_cooldown, 0)
        if not isinstance(self.lifecycle, Lifecycle):
            raise StateValidationError("lifecycle must be active or destroyed")
        if (self.lifecycle is Lifecycle.ACTIVE) != (self.health > 0):
            raise StateValidationError("Active health must be positive and destroyed health zero")
