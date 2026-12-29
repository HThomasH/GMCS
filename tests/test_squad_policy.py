"""Verify the two squad rules with small, authorized observation fixtures."""

import pytest
from test_tactical_policy import CATALOG, contact, decide, observation

from gmcs.actions import Action, Direction
from gmcs.squad_policy import SquadPolicy
from gmcs.tactical_policy import TacticalPolicy
from gmcs.units import UnitType


def assert_follows_the_tactic(inputs):
    assert decide(SquadPolicy(CATALOG), inputs) == decide(TacticalPolicy(CATALOG), inputs)


def test_a_drone_steps_back_while_reloading():
    # Worked example: the drone is at (6, 6) and has just fired at the enemy at (6, 4).
    # A diagonal step ends 3.2 cells away, farther than a straight step (3 cells).
    inputs = observation(contact((6, 4)), kind=UnitType.DRONE, health=45, cooldown=1)
    assert decide(SquadPolicy(CATALOG), inputs) == Action.move(Direction.NE)
    assert_follows_the_tactic(
        observation(contact((6, 4)), kind=UnitType.DRONE, health=45, cooldown=0))


@pytest.mark.parametrize("cooldown", (0, 3))
def test_a_tank_closes_in_on_a_distant_enemy(cooldown):
    # Worked example: the tank at (6, 6) sees an enemy at (6, 2), beyond its range of 3.
    inputs = observation(contact((6, 2)), cooldown=cooldown)
    assert decide(SquadPolicy(CATALOG), inputs) == Action.move(Direction.W)


def test_a_tank_with_any_enemy_in_range_follows_the_tactic():
    assert_follows_the_tactic(observation(contact((6, 2)), contact((6, 4), uid=11), cooldown=1))


@pytest.mark.parametrize("inputs", (
    observation(tick=22),
    observation(contact((6, 2)), health=200, cooldown=2.5, kind=UnitType.SHIP, terrain_code=1),
    observation(contact((6, 4)), targets=(10,), kind=UnitType.DRONE, health=45, cooldown=1),
    observation(contact((6, 4)), kind=UnitType.DRONE, health=45, cooldown=1,
                moves=(Direction.W,)),
))
def test_ships_shots_and_blocked_steps_follow_the_tactic(inputs):
    assert_follows_the_tactic(inputs)
