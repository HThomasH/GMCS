"""Short movement choices a network can make instead of following the tactical policy.

Each maneuver uses one unit's authorized report. Shots always remain with the
tactical policy, so a maneuver only replaces its movement, waiting and pivots.
"""

from dataclasses import replace
from math import dist

from gmcs.actions import Action
from gmcs.movement import plan_move
from gmcs.policies import UnitDecisionInput
from gmcs.reference_navigation import shortest_move, staging_goal

MANEUVERS = ("follow", "wait", "advance", "regroup", "approach", "retreat")


def _visible(inputs: UnitDecisionInput, *, allies: bool):
    report = inputs.report
    return [memory.contact.position for memory in report.contacts if memory.current
            and (memory.contact.team_id == report.own_unit.team_id) == allies]


def sees_enemy(inputs: UnitDecisionInput) -> bool:
    return bool(_visible(inputs, allies=False))


def available(inputs: UnitDecisionInput) -> tuple[bool, ...]:
    """Regrouping needs a visible ally. Approach and retreat need a visible enemy."""
    ally, enemy = bool(_visible(inputs, allies=True)), sees_enemy(inputs)
    return True, True, True, ally, enemy, enemy


def maneuver_action(name: str, inputs: UnitDecisionInput) -> Action:
    """Return one legal step of a maneuver, or idle when no step makes progress."""
    if name == "wait":
        return Action.idle()
    if name == "advance":
        report = replace(inputs.report, goal=staging_goal(inputs.report))
        direction = shortest_move(replace(inputs, report=report))
        return Action.idle() if direction is None else Action.move(direction)
    if name not in ("regroup", "approach", "retreat"):
        raise ValueError(f"Unknown maneuver: {name!r}")
    origin = inputs.report.own_unit.position
    cells = _visible(inputs, allies=name == "regroup")
    if not cells:
        return Action.idle()
    target = min(cells, key=lambda cell: (dist(cell, origin), cell))
    sign = -1 if name == "retreat" else 1
    steps = [(sign * dist(plan_move(origin, direction).destination, target), i, direction)
             for i, direction in enumerate(inputs.mask.directions)]
    if not steps or min(steps)[0] >= sign * dist(origin, target):
        return Action.idle()
    return Action.move(min(steps)[2])
