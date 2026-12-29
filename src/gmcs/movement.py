"""Plan, check and resolve a batch of simultaneous grid moves."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from math import isfinite, sqrt
from types import MappingProxyType

from numpy.random import Generator

from gmcs.actions import Direction as Direction
from gmcs.game_state import GameState, can_occupy
from gmcs.terrain import Cell
from gmcs.timing import advance_cooldown, ready_this_step
from gmcs.timing import validate_time_step as validate_time_step
from gmcs.units import Lifecycle, UnitState


class MoveStatus(StrEnum):
    READY = "ready"
    MOVED = "moved"
    UNKNOWN_UNIT = "unknown_unit"
    INACTIVE = "inactive"
    INVALID_DIRECTION = "invalid_direction"
    IMMOBILE = "immobile"
    COOLDOWN = "cooldown"
    OUT_OF_BOUNDS = "out_of_bounds"
    IMPASSABLE = "impassable"
    CORNER_BLOCKED = "corner_blocked"
    CONTEST_LOST = "contest_lost"
    OCCUPIED = "occupied"


_STEPS = {
    Direction.N: (-1, 0, 0),
    Direction.NE: (-1, 1, 45),
    Direction.E: (0, 1, 90),
    Direction.SE: (1, 1, 135),
    Direction.S: (1, 0, 180),
    Direction.SW: (1, -1, 225),
    Direction.W: (0, -1, 270),
    Direction.NW: (-1, -1, 315),
}


@dataclass(frozen=True, slots=True)
class MovePlan:
    destination: Cell
    distance: float
    heading: int
    flanks: tuple[Cell, ...]


@dataclass(frozen=True, slots=True)
class MovementResult:
    state: GameState
    outcomes: Mapping[int, MoveStatus]


@dataclass(frozen=True, slots=True)
class _EligibleMove:
    plan: MovePlan
    duration: float


def plan_move(origin: Cell, direction: Direction | str) -> MovePlan:
    """Translate a direction into geometry without reading terrain or units."""
    row, column = origin
    dr, dc, heading = _STEPS[Direction(direction)]
    diagonal = dr != 0 and dc != 0
    return MovePlan(
        destination=(row + dr, column + dc),
        distance=sqrt(2) if diagonal else 1.0,
        heading=heading,
        flanks=((row + dr, column), (row, column + dc)) if diagonal else (),
    )


def _validate_move(
    state: GameState, unit: UnitState | None, direction: Direction | str, time_step: float,
) -> MoveStatus | _EligibleMove:
    if unit is None:
        return MoveStatus.UNKNOWN_UNIT
    if unit.lifecycle is not Lifecycle.ACTIVE:
        return MoveStatus.INACTIVE
    try:
        plan = plan_move(unit.position, direction)
    except ValueError:
        return MoveStatus.INVALID_DIRECTION
    speed = state.specs[unit.unit_type].movement_speed
    if speed == 0:
        return MoveStatus.IMMOBILE
    duration = plan.distance * (1 / speed)
    if not isfinite(duration):
        return MoveStatus.IMMOBILE
    if not ready_this_step(unit.movement_cooldown, time_step):
        return MoveStatus.COOLDOWN
    try:
        if not can_occupy(state.terrain, unit.unit_type, plan.destination):
            return MoveStatus.IMPASSABLE
    except IndexError:
        return MoveStatus.OUT_OF_BOUNDS
    if any(not can_occupy(state.terrain, unit.unit_type, cell) for cell in plan.flanks):
        return MoveStatus.CORNER_BLOCKED
    return _EligibleMove(plan, duration)


def validate_move(
    state: GameState, unit_id: int, direction: Direction | str, *, time_step: float,
) -> MoveStatus:
    """Check individual eligibility. Destination occupancy is resolved with the batch."""
    seconds = validate_time_step(time_step)
    state.validate()
    if type(unit_id) is not int or unit_id < 0:
        raise ValueError("Move proposal unit IDs must be nonnegative integers")
    try:
        unit = state.get_unit(unit_id)
    except KeyError:
        unit = None
    check = _validate_move(state, unit, direction, seconds)
    return MoveStatus.READY if isinstance(check, _EligibleMove) else check


def legal_move_directions(
    state: GameState, unit_id: int, *, time_step: float, validated: bool = False,
) -> tuple[Direction, ...]:
    """List individually eligible moves without checking joint occupancy.

    Pass validated=True only for a state that was checked and has not changed since.
    """
    seconds = validate_time_step(time_step)
    if not validated:
        state.validate()
    unit = state.get_unit(unit_id)
    return tuple(
        direction for direction in Direction
        if isinstance(_validate_move(state, unit, direction, seconds), _EligibleMove)
    )


def _cycle_members(
    eligible: Mapping[int, _EligibleMove], occupants: Mapping[Cell, int],
) -> set[int]:
    """Find closed cycles in the graph from each mover to its destination's occupant."""
    visited: set[int] = set()
    members: set[int] = set()
    for start in eligible:
        path: dict[int, int] = {}
        current: int | None = start
        while (
            current is not None and current in eligible and current not in visited
            and current not in path
        ):
            path[current] = len(path)
            current = occupants.get(eligible[current].plan.destination)
        if current in path:
            members.update(list(path)[path[current]:])
        visited.update(path)
    return members


def _resolve(
    eligible: Mapping[int, _EligibleMove], positions: Mapping[int, Cell], rng: Generator,
) -> set[int]:
    occupants = {cell: unit_id for unit_id, cell in positions.items()}
    contenders: dict[Cell, list[int]] = defaultdict(list)
    for unit_id in sorted(eligible):
        contenders[eligible[unit_id].plan.destination].append(unit_id)
    winners = _cycle_members(eligible, occupants)
    for vacancy in sorted(contenders.keys() - occupants.keys()):
        # Winning a vacancy creates exactly one new vacancy at the mover's origin.
        while candidates := contenders.get(vacancy):
            index = 0 if len(candidates) == 1 else rng.integers(len(candidates))
            winner = candidates[index]
            winners.add(winner)
            vacancy = positions[winner]
    return winners


def _execute(
    state: GameState, accepted: Mapping[int, _EligibleMove], time_step: float,
) -> GameState:
    units = []
    for unit in sorted(state.units, key=lambda unit: unit.unit_id):
        move = accepted.get(unit.unit_id)
        if move is None:
            units.append(replace(
                unit, movement_cooldown=advance_cooldown(unit.movement_cooldown, time_step)
            ))
        else:
            units.append(replace(
                unit,
                position=move.plan.destination,
                orientation=move.plan.heading,
                movement_cooldown=advance_cooldown(
                    unit.movement_cooldown, time_step, move.duration
                ),
            ))
    return replace(state, units=tuple(units))


def resolve_movement(
    state: GameState,
    proposals: Mapping[int, Direction | str],
    rng: Generator,
    *,
    time_step: float,
) -> MovementResult:
    """Resolve the joint proposals and return a successor without mutating the input."""
    seconds = validate_time_step(time_step)
    state.validate()
    if any(type(unit_id) is not int or unit_id < 0 for unit_id in proposals):
        raise ValueError("Move proposal unit IDs must be nonnegative integers")
    units = {unit.unit_id: unit for unit in state.units}
    positions = {
        unit.unit_id: unit.position for unit in state.units if unit.lifecycle is Lifecycle.ACTIVE
    }
    eligible: dict[int, _EligibleMove] = {}
    outcomes: dict[int, MoveStatus] = {}
    for unit_id, direction in sorted(proposals.items()):
        check = _validate_move(state, units.get(unit_id), direction, seconds)
        if isinstance(check, _EligibleMove):
            eligible[unit_id] = check
            outcomes[unit_id] = MoveStatus.READY
        else:
            outcomes[unit_id] = check
    winners = _resolve(eligible, positions, rng)
    accepted = {unit_id: eligible[unit_id] for unit_id in winners}
    filled = {move.plan.destination for move in accepted.values()}
    for unit_id, move in eligible.items():
        if unit_id in winners:
            outcomes[unit_id] = MoveStatus.MOVED
        elif move.plan.destination in filled:
            outcomes[unit_id] = MoveStatus.CONTEST_LOST
        else:
            outcomes[unit_id] = MoveStatus.OCCUPIED
    return MovementResult(_execute(state, accepted, seconds), MappingProxyType(outcomes))
