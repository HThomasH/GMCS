"""Worked examples of the scripted policies, maneuvers and orders."""

import pytest
from scenes import (
    CAPACITY,
    DRONE,
    PLAIN,
    SHIP,
    TANK,
    listed,
    play,
    random_network,
    stubborn,
    unit,
)

from gmcs.actions import Action, ActionKind, Direction
from gmcs.simulator import ENGAGE, FIXED, HOLD, MANEUVERS, RULE, Brain

N, NE, E, SE, S, SW, W, NW = Direction


def decide(brain, *units):
    """The action of unit 0 when every unit uses the same brain."""
    brain = Brain(brain) if isinstance(brain, str) else brain
    return play(*units, terrain=PLAIN, brains=[brain] * len(units)).decide()[0]


def own(kind=TANK, cell=(8, 8), heading=270, **changes):
    return unit(0, 0, cell, kind, heading=heading, **changes)


def enemy(cell, unit_id=1, kind=TANK, heading=90, **changes):
    return unit(unit_id, 1, cell, kind, heading=heading, **changes)


@pytest.mark.parametrize("brain", ("tactical", "squad", "pursuit"))
def test_scripted_policies_shoot_what_they_can(brain):
    assert decide(brain, own(), enemy((8, 6))) == Action.attack(1)


def test_a_kill_comes_before_a_nearer_target_and_before_a_retreat():
    scene = own(health=45), enemy((8, 7)), enemy((8, 5), 2, health=45)
    assert decide("tactical", *scene) == Action.attack(2)


def test_a_threatened_tank_escapes_while_it_reloads():
    action = decide("tactical", own(health=45, attack_cooldown=3.5), enemy((8, 5)))
    assert action.kind is ActionKind.MOVE and action.direction in (N, NE, E, SE, S)


def test_a_ship_keeps_a_safe_firing_position():
    # The tank is 3.6 cells away: within the range of the ship (4), beyond its own (3).
    ship = own(SHIP, (1, 8), 180, attack_cooldown=2.5)
    assert decide("tactical", ship, enemy((4, 6), heading=0)) == Action.idle()


def test_an_unseen_shot_makes_a_tank_turn_around():
    game = play(own(), enemy((8, 10), heading=270), terrain=PLAIN, brains=[Brain("tactical")] * 2)
    game.step({1: Action.attack(0)})
    assert game.decide()[0] == Action.pivot(E)


def test_a_policy_without_contact_explores():
    action = decide("tactical", own(), enemy((2, 13)))
    assert action.kind is ActionKind.MOVE


def test_pursuit_waits_in_range_and_approaches_otherwise():
    assert decide("pursuit", own(attack_cooldown=2), enemy((8, 6))) == Action.idle()
    assert decide("pursuit", own(), enemy((8, 4))) == Action.move(W)


def test_a_squad_drone_steps_back_while_it_reloads():
    # A diagonal step ends 3.2 cells away, farther than a straight step (3 cells).
    drone = own(DRONE, attack_cooldown=1)
    assert decide("squad", drone, enemy((8, 6))) == Action.move(NE)


@pytest.mark.parametrize("cooldown", (0, 3))
def test_a_squad_tank_closes_in_on_a_distant_enemy(cooldown):
    # The enemy is 4 cells away, beyond the range of 3.
    assert decide("squad", own(attack_cooldown=cooldown), enemy((8, 4))) == Action.move(W)


@pytest.mark.parametrize("scene", (
    (own(attack_cooldown=1), enemy((8, 4)), enemy((8, 6), 2)),
    (own(SHIP, (1, 8), 180, attack_cooldown=2.5), enemy((4, 6))),
    (own(DRONE), enemy((8, 6))),
))
def test_a_squad_follows_the_tactical_policy_otherwise(scene):
    assert decide("squad", *scene) == decide("tactical", *scene)


@pytest.mark.parametrize("name, expected", (
    ("wait", {None}), ("regroup", {E}), ("approach", {W}), ("retreat", {NE, E, SE}),
))
def test_maneuvers(name, expected):
    # An ally is 3 cells to the east and a reloading tank faces an enemy 4 cells to the west.
    brain = stubborn("tactical_maneuvers", MANEUVERS.index(name))
    scene = own(attack_cooldown=3), enemy((8, 4)), unit(2, 0, (8, 11))
    seeing = play(*scene, terrain=PLAIN, brains=[brain] * 3, field_of_view=360)
    assert seeing.decide()[0].direction in expected
    assert seeing.choice(0) == MANEUVERS.index(name)


def test_a_maneuver_never_replaces_a_shot():
    brain = stubborn("tactical_maneuvers", MANEUVERS.index("retreat"))
    assert decide(brain, own(), enemy((8, 6))) == Action.attack(1)


def test_a_maneuver_that_needs_an_enemy_is_not_available_without_one():
    brain = stubborn("tactical_maneuvers", MANEUVERS.index("retreat"))
    game = play(own(), enemy((2, 13)), terrain=PLAIN, brains=[brain] * 2)
    game.decide()
    assert game.choice(0) != MANEUVERS.index("retreat")


@pytest.mark.parametrize("command", ("centralized", "independent"))
def test_an_order_to_follow_the_rule_gives_the_squad_action(command):
    scene = own(DRONE, attack_cooldown=1), enemy((8, 6))
    assert decide(stubborn(command, RULE), *scene) == decide("squad", *scene)
    assert decide(stubborn(command, HOLD), own(), enemy((8, 6))) == Action.idle()


def test_only_centralized_control_sends_a_unit_toward_an_enemy_seen_by_another():
    # The tank looks away. Its drone sees the enemy to the south.
    scene = own(heading=0), enemy((13, 8)), unit(2, 0, (9, 9), DRONE)
    orders = {}
    for command in ("centralized", "independent"):
        game = play(*scene, terrain=PLAIN, brains=[stubborn(command, ENGAGE)] * 3)
        assert game.look(0).contacts == ()
        orders[command] = game.decide()[0], game.choice(0)
    assert orders["centralized"] == (Action.move(S), ENGAGE)
    # Without a known enemy, the order does not exist.
    assert orders["independent"][1] != ENGAGE


def test_a_shared_sighting_never_allows_a_shot():
    # The enemy is in range of the tank, behind its back. Only the drone sees it.
    scene = own(heading=0), enemy((10, 8)), unit(2, 0, (9, 9), DRONE)
    game = play(*scene, terrain=PLAIN, brains=[stubborn("centralized", ENGAGE)] * 3)
    actions = game.decide()
    assert actions[0].kind is not ActionKind.ATTACK and actions[2] == Action.attack(1)


@pytest.mark.parametrize("controller", ("tactical_maneuvers", "centralized", "independent"))
def test_a_network_for_smaller_teams_reads_the_nearest_enemies(controller):
    # A network for 2 units meets 3 enemies. The one farthest from its drone comes first in ID
    # order. Its choices must not depend on it, but they depend on the others.
    far, near, nearest = (8, 3), (8, 5), (8, 6)

    def choices(*cells):
        found = []
        for seed in range(30):
            brain = random_network(controller, capacity=2, seed=seed)
            assert brain.capacity == 2
            game = play(own(DRONE), *(enemy(cell, i) for i, cell in enumerate(cells, start=1)),
                        terrain=PLAIN, brains=[brain] * (1 + len(cells)))
            game.decide()
            found.append(game.choice(0))
        return found

    assert choices(far, near, nearest) == choices(near, nearest)
    assert choices(far, near, nearest) != choices(far, nearest)


@pytest.mark.parametrize("cell, ahead", (((3, 3), E), ((12, 12), W)))
def test_ordered_directions_are_seen_from_the_side_of_the_unit(cell, ahead):
    # Both teams read the map from their own start, so one network can play either side.
    first_move, first_turn = ENGAGE + CAPACITY, ENGAGE + CAPACITY + 8
    scene = own(cell=cell, heading=0), enemy((8, 8), health=1, heading=0)
    east = list(Direction).index(E)
    assert decide(stubborn("centralized", first_move + east), *scene) == Action.move(ahead)
    assert decide(stubborn("centralized", first_turn + east), *scene) == Action.pivot(ahead)


@pytest.mark.parametrize("command", ("centralized", "independent"))
def test_orders_of_a_network_with_lists(command):
    # Orders after hold: eight moves, eight turns, then one per enemy. Team 0 starts in the
    # south-east here, so its network sees the map turned by 180 degrees.
    scene = own(DRONE, attack_cooldown=1), enemy((8, 6))
    assert decide(listed(command, RULE), *scene) == decide("squad", *scene)
    assert decide(listed(command, HOLD), *scene) == Action.idle()
    game = play(own(), enemy((2, 13)), terrain=PLAIN, brains=[listed(command, 2)] * 2)
    turned = game.decide()[0].direction
    assert turned in (N, S)
    game = play(own(), enemy((2, 13)), terrain=PLAIN, brains=[listed(command, 10)] * 2)
    assert game.decide()[0] == Action.pivot(turned)
    assert decide(listed(command, FIXED), own(), enemy((8, 6))) == Action.attack(1)


def test_a_network_with_lists_shares_sightings_only_under_centralized_control():
    # The tank looks away. Its drone sees the enemy to the south.
    scene = own(heading=0), enemy((13, 8)), unit(2, 0, (9, 9), DRONE)
    game = play(*scene, terrain=PLAIN, brains=[listed("centralized", FIXED)] * 3)
    assert game.decide()[0] == Action.move(S) and game.choice(0) == FIXED
    game = play(*scene, terrain=PLAIN, brains=[listed("independent", FIXED)] * 3)
    game.decide()
    assert game.choice(0) < FIXED


def test_an_independent_network_with_lists_ignores_what_its_unit_cannot_see():
    # The enemy behind the tank changes the orders of a centralized team only.
    differ = {}
    for command in ("centralized", "independent"):
        runs = []
        for cell in ((13, 8), (13, 10)):
            orders = []
            for seed in range(30):
                scene = own(heading=0), enemy(cell), unit(2, 0, (13, 13), DRONE)
                game = play(*scene, terrain=PLAIN, brains=[listed(command, seed=seed)] * 3)
                game.decide()
                orders.append(game.choice(0))
            runs.append(orders)
        differ[command] = runs[0] != runs[1]
    assert differ == {"centralized": True, "independent": False}
