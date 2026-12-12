"""Authoritative game state and read access to units, teams and occupancy."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from gmcs.terrain import Cell, Passage, TerrainMap
from gmcs.units import (
    Lifecycle,
    StateValidationError,
    UnitSpec,
    UnitState,
    UnitType,
    validate_specs,
)


@dataclass(frozen=True, slots=True)
class TeamState:
    """The identity of a participating team. Membership is derived from units."""

    team_id: int

    def __post_init__(self) -> None:
        if type(self.team_id) is not int or self.team_id < 0:
            raise StateValidationError("team_id must be a nonnegative integer")


def can_occupy(terrain: TerrainMap, unit_type: UnitType, position: Cell) -> bool:
    """Check whether a cell's terrain supports the unit type."""
    if unit_type is UnitType.TANK:
        return terrain.is_passable(position, Passage.GROUND)
    if unit_type is UnitType.SHIP:
        return terrain.is_passable(position, Passage.WATER)
    if unit_type is UnitType.DRONE:
        terrain.terrain_at(position)
        return True
    raise StateValidationError(f"Unknown unit type: {unit_type!r}")


@dataclass(frozen=True, slots=True)
class GameState:
    """Own the terrain, shared specs and roster while allowing unit fields to change."""

    terrain: TerrainMap
    specs: Mapping[UnitType, UnitSpec]
    teams: tuple[TeamState, ...]
    units: tuple[UnitState, ...]
    _episode_tick: tuple[object, int] | None = field(
        default=None, init=False, repr=False, compare=False,
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "specs", MappingProxyType(dict(self.specs)))
        object.__setattr__(self, "teams", tuple(self.teams))
        object.__setattr__(self, "units", tuple(self.units))
        self.validate()

    def validate(self) -> None:
        """Check the current state after edits and before publishing a snapshot."""
        if not isinstance(self.terrain, TerrainMap):
            raise StateValidationError("Game state requires a validated TerrainMap")
        validate_specs(self.specs)
        if len(self.teams) != 2 or any(not isinstance(team, TeamState) for team in self.teams):
            raise StateValidationError("Game state requires exactly two team records")
        team_ids = {team.team_id for team in self.teams}
        if len(team_ids) != 2:
            raise StateValidationError("Team IDs must be unique")

        unit_ids: set[int] = set()
        occupied: set[Cell] = set()
        for unit in self.units:
            if not isinstance(unit, UnitState) or not isinstance(unit.unit_type, UnitType):
                raise StateValidationError("Every unit must be a UnitState with a valid type")
            unit.validate(self.specs[unit.unit_type])
            if unit.unit_id in unit_ids:
                raise StateValidationError(f"Duplicate unit ID {unit.unit_id}")
            unit_ids.add(unit.unit_id)
            if unit.team_id not in team_ids:
                raise StateValidationError(f"Unknown team {unit.team_id} for unit {unit.unit_id}")
            try:
                passable = can_occupy(self.terrain, unit.unit_type, unit.position)
            except IndexError as error:
                raise StateValidationError(f"Unit {unit.unit_id} is outside the grid") from error
            if not passable:
                raise StateValidationError(f"Unit {unit.unit_id} is on unsuitable terrain")
            if unit.lifecycle is Lifecycle.ACTIVE:
                if unit.position in occupied:
                    raise StateValidationError(f"Active units overlap at {unit.position}")
                occupied.add(unit.position)

    def get_unit(self, unit_id: int) -> UnitState:
        for unit in self.units:
            if unit.unit_id == unit_id:
                return unit
        raise KeyError(unit_id)

    def units_for_team(self, team_id: int) -> tuple[UnitState, ...]:
        """Return the team's units, including destroyed units."""
        if not any(team.team_id == team_id for team in self.teams):
            raise KeyError(team_id)
        return tuple(unit for unit in self.units if unit.team_id == team_id)

    def occupant_at(self, position: Cell) -> UnitState | None:
        """Return the active occupant, if any, at a valid cell."""
        self.terrain.terrain_at(position)
        return next(
            (unit for unit in self.units
             if unit.position == position and unit.lifecycle is Lifecycle.ACTIVE),
            None,
        )
