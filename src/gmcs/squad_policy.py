"""The tactical policy plus two simple movement rules.

The rules never replace a shot, and any other decision stays with the unchanged
tactical policy. Each unit uses only its own report. See docs/squad_policy.md.
"""

from math import dist

from gmcs.actions import Action, ActionKind
from gmcs.reference_navigation import nearest_step, visible_positions
from gmcs.tactical_policy import TacticalPolicy
from gmcs.units import UnitType


class SquadPolicy(TacticalPolicy):
    """Create one instance per unit and episode, like the tactical policy."""

    def _decide(self, inputs, rng, autonomous):
        # The tactical policy always decides first, so its memory stays up to date.
        action = super()._decide(inputs, rng, autonomous)
        if action.kind is ActionKind.ATTACK:
            return action
        report = inputs.report
        own = report.own_unit
        kind = UnitType(own.unit_type)
        enemies = visible_positions(report, allies=False)
        step = None
        if kind is UnitType.DRONE and own.attack_cooldown > 0:
            step = nearest_step(inputs, enemies, away=True)
        elif kind is UnitType.TANK and all(
            dist(own.position, cell) > report.own_spec.interaction_range for cell in enemies
        ):
            step = nearest_step(inputs, enemies)
        return action if step is None else Action.move(step)
