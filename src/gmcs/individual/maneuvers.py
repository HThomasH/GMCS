"""Short movement choices a network can make instead of following the tactical policy.

Each maneuver uses one unit's authorized report. Shots always remain with the
tactical policy, so a maneuver only replaces its movement, waiting and pivots.
"""

from dataclasses import replace

from gmcs.actions import Action
from gmcs.policies import UnitDecisionInput
from gmcs.reference_navigation import (
    nearest_step,
    shortest_move,
    staging_goal,
    visible_positions,
)

MANEUVERS = ("follow", "wait", "advance", "regroup", "approach", "retreat")


def sees_enemy(inputs: UnitDecisionInput) -> bool:
    return bool(visible_positions(inputs.report, allies=False))


def available(inputs: UnitDecisionInput) -> tuple[bool, ...]:
    """Regrouping needs a visible ally. Approach and retreat need a visible enemy."""
    ally, enemy = bool(visible_positions(inputs.report, allies=True)), sees_enemy(inputs)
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
    cells = visible_positions(inputs.report, allies=name == "regroup")
    direction = nearest_step(inputs, cells, away=name == "retreat")
    return Action.idle() if direction is None else Action.move(direction)
