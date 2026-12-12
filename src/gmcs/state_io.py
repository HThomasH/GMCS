"""Versioned JSON-compatible game-state snapshots."""

from dataclasses import asdict, fields

from gmcs.game_state import GameState, TeamState
from gmcs.terrain import Cell, TerrainMap
from gmcs.units import Lifecycle, StateValidationError, UnitState, UnitType, parse_specs


def state_to_dict(state: GameState) -> dict:
    """Validate the state and export a detached snapshot of all authoritative fields."""
    state.validate()
    units = []
    for unit in state.units:
        record = asdict(unit)
        record.update(
            unit_type=unit.unit_type.value,
            lifecycle=unit.lifecycle.value,
            position=list(unit.position),
        )
        units.append(record)
    return {
        "version": 1,
        "terrain": {"cells": state.terrain.cells.tolist(), "start": list(state.terrain.starts[0])},
        "specs": {kind.value: asdict(spec) for kind, spec in state.specs.items()},
        "teams": [team.team_id for team in state.teams],
        "units": units,
    }


def _record(value: object, fields: set[str], context: str) -> dict:
    if not isinstance(value, dict) or set(value) != fields:
        raise StateValidationError(f"{context} requires fields: {', '.join(sorted(fields))}")
    return value


def _cell(value: object) -> Cell:
    if not isinstance(value, list) or len(value) != 2 or any(type(i) is not int for i in value):
        raise StateValidationError("Snapshot coordinates must be lists of two integers")
    return value[0], value[1]


def _read_unit(data: object) -> UnitState:
    record = _record(data, {field.name for field in fields(UnitState)}, "Unit record")
    return UnitState(**(record | {
        "unit_type": UnitType(record["unit_type"]),
        "lifecycle": Lifecycle(record["lifecycle"]),
        "position": _cell(record["position"]),
    }))


def state_from_dict(data: object) -> GameState:
    """Reconstruct and validate an independent state from a decoded JSON object."""
    snapshot = _record(data, {"version", "terrain", "specs", "teams", "units"}, "Snapshot")
    if type(snapshot["version"]) is not int or snapshot["version"] != 1:
        raise StateValidationError("Snapshot version must be the integer 1")
    terrain = _record(snapshot["terrain"], {"cells", "start"}, "Terrain record")
    if not isinstance(snapshot["teams"], list) or not isinstance(snapshot["units"], list):
        raise StateValidationError("Snapshot teams and units must be lists")
    try:
        return GameState(
            terrain=TerrainMap(terrain["cells"], start=_cell(terrain["start"])),
            specs=parse_specs(snapshot["specs"]),
            teams=tuple(TeamState(team_id) for team_id in snapshot["teams"]),
            units=tuple(_read_unit(record) for record in snapshot["units"]),
        )
    except StateValidationError:
        raise
    except (TypeError, ValueError) as error:
        raise StateValidationError(f"Invalid snapshot: {error}") from error
