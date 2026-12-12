"""Small, reproducible baseline policies using only authorized reports and masks."""

from __future__ import annotations

from math import dist
from typing import TYPE_CHECKING

from gmcs.actions import Action
from gmcs.communication import ControllerReport, Instruction
from gmcs.goals import Goal
from gmcs.policies import UnitPolicies
from gmcs.reference_navigation import patrol_destination, shortest_move, staging_goal
from gmcs.units import UnitType

if TYPE_CHECKING:
    from numpy.random import Generator


def direct_destination_controller(
    report: ControllerReport, rng: Generator,
) -> dict[int, Instruction]:
    """Assign staging goals and continue reached ship goals with water patrols."""
    active = sorted(
        (unit for unit in report.unit_reports if unit.own_unit.lifecycle == "active"),
        key=lambda unit: unit.own_unit.unit_id,
    )
    reserved = {
        unit.goal.destination for unit in active
        if unit.goal is not None and unit.goal.destination is not None
    }
    instructions = {}
    for unit in active:
        goal = unit.goal or staging_goal(unit, reserved)
        if (
            unit.own_unit.unit_type == UnitType.SHIP
            and goal.destination == unit.own_unit.position
        ):
            waypoint = patrol_destination(unit, reserved)
            if waypoint is not None:
                row, col = waypoint
                goal = Goal.goto(col, row)
        if goal.destination is not None:
            reserved.add(goal.destination)
        instructions[unit.own_unit.unit_id] = Instruction(goal, parameters=unit.parameters)
    return instructions


def _random_goal(inputs, rng):
    size = inputs.report.terrain.size
    origin = inputs.report.own_unit.position
    if size * size == 1:
        return Goal.hold()
    index = int(rng.integers(size * size - 1))
    own_index = origin[0] * size + origin[1]
    if index >= own_index:
        index += 1
    row, column = divmod(index, size)
    return Goal.goto(column, row)


def _random_move(inputs, rng):
    directions = inputs.mask.directions
    return directions[int(rng.integers(len(directions)))]


def _random_target(inputs, rng):
    targets = inputs.mask.targets
    return targets[int(rng.integers(len(targets)))]


def _random_action(inputs, move, target, rng):
    # The proposals are uniform within each kind; weighting kinds by their
    # number of legal payloads gives each final action equal probability.
    count_moves = len(inputs.mask.directions) if move is not None else 0
    count_targets = len(inputs.mask.targets) if target is not None else 0
    count = count_moves + count_targets + int(inputs.mask.idle)
    if not count:
        raise ValueError("No legal action available")
    choice = int(rng.integers(count))
    if choice < count_moves:
        return Action.move(move)
    if choice < count_moves + count_targets:
        return Action.attack(target)
    return Action.idle()


def random_legal_policies() -> UnitPolicies:
    """Choose a random other map cell, then sample final legal actions uniformly.

    In centralized mode the assigned goal replaces the random cell. Goal-based
    movement restrictions apply before sampling. A one-cell map selects HOLD.
    """
    return UnitPolicies(_random_goal, _random_move, _random_target, _random_action)


def _hold(inputs, rng):
    return Goal.hold()


def _none(inputs, rng):
    return None


def _idle(inputs, move, target, rng):
    if not inputs.mask.idle:
        raise ValueError("Idle is not legal")
    return Action.idle()


def stationary_policies() -> UnitPolicies:
    """Remain idle even when a centralized controller assigns movement."""
    return UnitPolicies(_hold, _none, _none, _idle)


def _rule_goal(inputs, rng):
    return staging_goal(inputs.report)


def _rule_move(inputs, rng):
    if inputs.mask.targets:
        return None
    report = inputs.report
    if report.own_unit.attack_cooldown > 0 and any(
        memory.current
        and memory.contact.team_id != report.own_unit.team_id
        and dist(report.own_unit.position, memory.contact.position)
        <= report.own_spec.interaction_range
        for memory in report.contacts
    ):
        return None
    return shortest_move(inputs)


def _rule_target(inputs, rng):
    return min(inputs.mask.targets)


def _rule_action(inputs, move, target, rng):
    if target is not None:
        return Action.attack(target)
    if move is not None:
        return Action.move(move)
    return _idle(inputs, move, target, rng)


def rule_based_policies() -> UnitPolicies:
    """Attack the lowest legal ID or follow a terrain-aware route."""
    return UnitPolicies(_rule_goal, _rule_move, _rule_target, _rule_action)
