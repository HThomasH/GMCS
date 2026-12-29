"""Interaction eligibility and deterministic damage from joint attack proposals."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from fractions import Fraction
from math import atan2, degrees, dist, floor, isfinite
from types import MappingProxyType

from gmcs.actions import Direction
from gmcs.game_state import GameState
from gmcs.perception import can_see_cell
from gmcs.timing import advance_cooldown, ready_this_step, validate_time_step
from gmcs.units import Lifecycle, UnitState


class InteractionStatus(StrEnum):
    READY = "ready"
    HIT = "hit"
    UNKNOWN_ATTACKER = "unknown_attacker"
    UNKNOWN_TARGET = "unknown_target"
    INACTIVE_ATTACKER = "inactive_attacker"
    INACTIVE_TARGET = "inactive_target"
    FRIENDLY_TARGET = "friendly_target"
    COOLDOWN = "cooldown"
    OUT_OF_RANGE = "out_of_range"
    NOT_VISIBLE = "not_visible"
    INVALID_ATTACK_PERIOD = "invalid_attack_period"


@dataclass(frozen=True, slots=True)
class InteractionResult:
    state: GameState
    outcomes: Mapping[int, InteractionStatus]
    incoming_fire_directions: Mapping[int, Direction] = field(
        default_factory=lambda: MappingProxyType({})
    )


def _check_attack(
    state: GameState, attacker: UnitState | None, target: UnitState | None, time_step: float,
) -> InteractionStatus:
    if attacker is None:
        return InteractionStatus.UNKNOWN_ATTACKER
    if attacker.lifecycle is not Lifecycle.ACTIVE:
        return InteractionStatus.INACTIVE_ATTACKER
    if target is None:
        return InteractionStatus.UNKNOWN_TARGET
    if target.lifecycle is not Lifecycle.ACTIVE:
        return InteractionStatus.INACTIVE_TARGET
    if attacker.team_id == target.team_id:
        return InteractionStatus.FRIENDLY_TARGET
    if not ready_this_step(attacker.attack_cooldown, time_step):
        return InteractionStatus.COOLDOWN
    spec = state.specs[attacker.unit_type]
    if not isfinite(1 / spec.attack_frequency):
        return InteractionStatus.INVALID_ATTACK_PERIOD
    if dist(attacker.position, target.position) > spec.interaction_range:
        return InteractionStatus.OUT_OF_RANGE
    if not can_see_cell(state.terrain, attacker, spec, target.position):
        return InteractionStatus.NOT_VISIBLE
    return InteractionStatus.READY


def _lookup(units: Mapping[int, UnitState], unit_id: int) -> UnitState | None:
    return units.get(unit_id) if type(unit_id) is int and unit_id >= 0 else None


def _decimal_quantity(value: int | float) -> int | Fraction:
    """Keep integral values exact and interpret floats by their decimal representation."""
    return value if isinstance(value, int) else Fraction(str(value))


def validate_interaction(
    state: GameState, attacker_id: int, target_id: int, *, time_step: float,
) -> InteractionStatus:
    """Check a single requested attack against the starting state."""
    seconds = validate_time_step(time_step)
    state.validate()
    units = {unit.unit_id: unit for unit in state.units}
    return _check_attack(state, _lookup(units, attacker_id), _lookup(units, target_id), seconds)


def legal_target_ids(
    state: GameState, attacker_id: int, *, time_step: float, validated: bool = False,
) -> tuple[int, ...]:
    """List legal targets in ID order, or raise KeyError for an unknown attacker.

    Pass validated=True only for a state that was checked and has not changed since.
    """
    seconds = validate_time_step(time_step)
    if not validated:
        state.validate()
    units = {unit.unit_id: unit for unit in state.units}
    attacker = _lookup(units, attacker_id)
    if attacker is None:
        raise KeyError(attacker_id)
    return tuple(sorted(
        target.unit_id
        for target in state.units
        if _check_attack(state, attacker, target, seconds) is InteractionStatus.READY
    ))


def resolve_interactions(
    state: GameState, proposals: Mapping[int, int], *, time_step: float,
    include_incoming_directions: bool = False,
) -> InteractionResult:
    """Apply one interaction batch using one snapshot and no random draws."""
    seconds = validate_time_step(time_step)
    if any(type(unit_id) is not int or unit_id < 0 for unit_id in proposals):
        raise ValueError("Interaction proposal attacker IDs must be nonnegative integers")

    snapshot = replace(state, units=tuple(
        replace(unit) for unit in sorted(state.units, key=lambda unit: unit.unit_id)
    ))
    units = {unit.unit_id: unit for unit in snapshot.units}
    damage: dict[int, int | Fraction] = defaultdict(int)
    delays: dict[int, float] = {}
    outcomes: dict[int, InteractionStatus] = {}
    strongest: dict[int, tuple[int | Fraction, int]] = {}
    for attacker_id, target_id in sorted(proposals.items()):
        check = _check_attack(snapshot, units.get(attacker_id), _lookup(units, target_id), seconds)
        if check is InteractionStatus.READY:
            spec = snapshot.specs[units[attacker_id].unit_type]
            hit_damage = _decimal_quantity(spec.damage)
            damage[target_id] += hit_damage
            if include_incoming_directions and hit_damage > 0:
                target = units[target_id]
                attacker = units[attacker_id]
                dr = attacker.position[0] - target.position[0]
                dc = attacker.position[1] - target.position[1]
                sector = (floor((degrees(atan2(dc, -dr)) % 360 + 22.5) / 45) % 8
                          if dr or dc else 8)
                previous = strongest.get(target_id)
                if previous is None or hit_damage > previous[0] or (
                    hit_damage == previous[0] and sector < previous[1]
                ):
                    strongest[target_id] = (hit_damage, sector)
            delays[attacker_id] = 1 / spec.attack_frequency
            outcomes[attacker_id] = InteractionStatus.HIT
        else:
            outcomes[attacker_id] = check

    for unit in snapshot.units:
        if unit.unit_id in damage:
            remaining = max(0, _decimal_quantity(unit.health) - damage[unit.unit_id])
            unit.health = float(remaining) if isinstance(remaining, Fraction) else remaining
        if unit.health == 0:
            unit.lifecycle = Lifecycle.DESTROYED
        unit.attack_cooldown = advance_cooldown(
            unit.attack_cooldown, seconds, delays.get(unit.unit_id, 0),
        )
    snapshot.validate()
    directions = {unit_id: tuple(Direction)[sector]
                  for unit_id, (_, sector) in strongest.items()
                  if sector < 8 and units[unit_id].lifecycle is Lifecycle.ACTIVE}
    return InteractionResult(snapshot, MappingProxyType(outcomes), MappingProxyType(directions))
