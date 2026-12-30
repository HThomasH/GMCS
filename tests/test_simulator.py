"""Worked examples of the game rules, resolved by the simulator."""

from dataclasses import replace
from itertools import product
from math import sqrt

import pytest
from scenes import CATALOG, DRONE, ISLAND, PLAIN, SHIP, TANK, play, unit

from gmcs.actions import Action, Direction
from gmcs.simulator import LIMITS, Brain, EndReason, World
from gmcs.units import Lifecycle, StateValidationError

N, NE, E, SE, S, SW, W, NW = Direction
FAR = (6, 6)


def cells(game):
    return [u.position for u in game.units]


def moves(**directions):
    return {int(i[1:]): Action.move(d) for i, d in directions.items()}


@pytest.mark.parametrize("direction, cell, heading", (
    (N, (7, 8), 0), (NE, (7, 9), 45), (E, (8, 9), 90), (SE, (9, 9), 135),
    (S, (9, 8), 180), (SW, (9, 7), 225), (W, (8, 7), 270), (NW, (7, 7), 315),
))
def test_a_move_turns_the_unit_and_lasts_its_distance(direction, cell, heading):
    game = play(unit(0, 0, (8, 8)), unit(1, 1, (3, 3)), terrain=PLAIN)
    game.step({0: Action.move(direction)})
    moved = game.units[0]
    assert (moved.position, moved.orientation) == (cell, heading)
    # A tank covers one cell per second and a tick lasts half a second.
    assert moved.movement_cooldown == pytest.approx((sqrt(2) if heading % 90 else 1) - 0.5)
    assert not game.look(0).moves
    with pytest.raises(ValueError, match="cannot move"):
        game.step({0: Action.move(direction)})


@pytest.mark.parametrize("kind, cell, blocked, free", (
    (SHIP, (0, 0), {N, NE, SE, SW, W, NW}, {E, S}),
    (TANK, (1, 1), {N, NE, SW, W, NW}, {E, SE, S}),
    # A diagonal needs both of its side cells, except for a drone.
    (TANK, (2, 3), {S, SE, SW}, {N, NE, E, W, NW}),
    (DRONE, (2, 3), set(), set(Direction)),
))
def test_terrain_limits_moves(kind, cell, blocked, free):
    assert set(play(unit(0, 0, cell, kind), unit(1, 1, FAR)).look(0).moves) == free
    assert free | blocked == set(Direction)


def test_a_chain_follows_into_vacated_cells_and_neighbors_can_swap():
    trio = unit(0, 0, (1, 1)), unit(1, 1, (1, 2)), unit(2, 0, (1, 3))
    game = play(*trio)
    game.step(moves(u0=E, u1=E, u2=E))
    assert cells(game) == [(1, 2), (1, 3), (1, 4)]
    game = play(*trio)
    game.step(moves(u0=E, u1=W))
    assert cells(game) == [(1, 2), (1, 1), (1, 3)]


def test_a_chain_behind_a_waiting_unit_does_not_move():
    game = play(unit(0, 0, (1, 1)), unit(1, 1, (1, 2)), unit(2, 0, (1, 3)))
    game.step(moves(u0=E, u1=E))
    assert cells(game) == [(1, 1), (1, 2), (1, 3)]
    assert game.units[0].movement_cooldown == 0


def test_a_cycle_moves_and_an_outside_unit_waits():
    game = play(unit(0, 0, (1, 1)), unit(1, 1, (1, 2)), unit(2, 0, (2, 2)), unit(3, 1, (2, 1)))
    game.step(moves(u0=E, u1=S, u2=NW, u3=N))
    assert cells(game) == [(1, 2), (2, 2), (1, 1), (2, 1)]


def test_one_contender_wins_a_cell_at_random_and_replays_with_the_seed():
    winners = []
    for seed in range(12):
        results = []
        for _ in range(2):
            game = play(unit(0, 0, (5, 1)), unit(1, 1, (5, 3)), seed=seed)
            game.step(moves(u0=E, u1=W))
            results.append(cells(game))
        assert results[0] == results[1]
        assert sorted(results[0]) in ([(5, 1), (5, 2)], [(5, 2), (5, 3)])
        winners.append(results[0].index((5, 2)))
    assert set(winners) == {0, 1}


def seen(kind, cell, target, heading=0, **stats):
    game = play(unit(0, 0, cell, kind, heading=heading), unit(1, 1, FAR), **stats)
    return bool(game.look(0).visible[8 * target[0] + target[1]])


def test_mountains_hide_what_lies_behind_except_from_drones():
    wide = {"field_of_view": 360, "vision_range": 7}
    assert seen(SHIP, (3, 0), (3, 3), **wide)  # The mountain itself is visible.
    assert not seen(SHIP, (3, 0), (3, 7), **wide) and seen(SHIP, (1, 0), (1, 7), **wide)
    # Only one of the two flanks of this diagonal is a mountain. It still blocks.
    assert not seen(TANK, (2, 3), (3, 2), **wide)
    assert seen(DRONE, (3, 2), (3, 5), **wide) and seen(DRONE, (2, 3), (3, 2), **wide)


def test_sight_is_mutual_and_symmetric_on_the_rotated_map():
    land = [c for c in product(range(8), repeat=2) if ISLAND.cells[c] == 0]
    views = {cell: play(unit(0, 0, cell), unit(1, 1, FAR if cell != FAR else (1, 1)),
                        field_of_view=360, vision_range=7).look(0).visible for cell in land}
    for a, b in product(land, repeat=2):
        clear = views[a][8 * b[0] + b[1]]
        assert clear == views[b][8 * a[0] + a[1]]
        assert clear == views[7 - a[0], 7 - a[1]][63 - 8 * b[0] - b[1]]


def test_vision_range_and_field_of_view_include_their_limits():
    view = {"heading": 135, "field_of_view": 360}
    assert seen(DRONE, (1, 1), (4, 5), **view, vision_range=5)
    assert not seen(DRONE, (1, 1), (4, 5), **view, vision_range=4.99)
    assert seen(DRONE, (1, 1), (1, 2), heading=135, field_of_view=90)
    assert not seen(DRONE, (1, 1), (1, 2), heading=135, field_of_view=89)
    assert seen(DRONE, (1, 1), (1, 1), vision_range=0)


def test_units_do_not_block_sight_and_only_enemies_in_range_are_targets():
    row = (unit(0, 0, (1, 1), heading=90), unit(1, 1, (1, 5), heading=270),
           unit(2, 0, (1, 2)), unit(3, 1, (1, 4)),
           unit(4, 0, (1, 3), health=0, lifecycle=Lifecycle.DESTROYED))
    game = play(*row)
    assert game.look(0).contacts == (1, 2, 3) and game.look(0).targets == (3,)
    assert game.look(4).contacts == () and not any(game.look(4).visible)
    assert play(*row, interaction_range=0).look(0).targets == ()
    with pytest.raises(ValueError, match="cannot attack"):
        game.step({0: Action.attack(1)})


def test_shots_use_the_positions_after_movement():
    # The target leaves the range of 3 cells before the shot.
    game = play(unit(0, 0, (1, 1), heading=90), unit(1, 1, (1, 4)))
    assert game.look(0).targets == (1,)
    assert game.step({0: Action.attack(1), **moves(u1=E)}) == ()
    assert game.units[1].health == 90 and game.units[0].attack_cooldown == 0


def test_a_shot_costs_its_period_and_damage_is_simultaneous():
    game = play(unit(0, 0, (5, 1), heading=90, health=45), unit(1, 1, (5, 2), heading=270),
                unit(2, 0, (5, 3), DRONE), unit(3, 1, (1, 1)))
    assert game.step({0: Action.attack(1), 1: Action.attack(0), 2: Action.attack(1)}) == (0, 1, 2)
    first, second, drone, _ = game.units
    assert first.lifecycle is Lifecycle.DESTROYED and first.health == 0
    assert second.health == 90 - 45 - 12
    assert second.attack_cooldown == 4 and drone.attack_cooldown == 0.5
    assert not game.look(1).targets
    with pytest.raises(ValueError, match="cannot move"):
        game.step(moves(u0=N))


def test_a_unit_learns_the_direction_of_the_strongest_hit():
    # Two drones hit harder together (24) but the tank has the strongest shot (45).
    game = play(unit(0, 0, (5, 2)), unit(1, 1, (4, 2), DRONE), unit(2, 1, (5, 3), heading=270),
                unit(3, 1, (4, 1), DRONE))
    assert game.step({i: Action.attack(0) for i in (1, 2, 3)}) == (1, 2, 3)
    look = game.look(0)
    assert game.units[0].health == 90 - 45 - 24 and look.incoming_fire is E
    # The hint gives no sight of the shooter and lasts one tick.
    assert 2 not in look.contacts and not look.allows(Action.attack(2))
    game.step({})
    assert game.look(0).incoming_fire is None


def test_a_turn_replaces_the_action_and_drones_cannot_turn():
    game = play(unit(0, 0, (5, 1), movement_cooldown=2), unit(1, 1, (5, 2), heading=270),
                unit(2, 0, (6, 1), DRONE))
    assert not game.look(0).moves and game.look(0).targets == ()
    game.step({0: Action.pivot(E), 1: Action.attack(0)})
    turned = game.units[0]
    assert (turned.position, turned.orientation, turned.movement_cooldown) == ((5, 1), 90, 1.5)
    assert game.look(0).targets == (1,) and game.look(0).incoming_fire is E
    assert game.look(2).pivots == ()
    with pytest.raises(ValueError, match="cannot pivot"):
        game.step({2: Action.pivot(E)})


def test_a_unit_remembers_the_last_sighting_only():
    game = play(unit(0, 0, (8, 8), DRONE), unit(1, 1, (8, 11)), terrain=PLAIN, vision_range=3)
    assert game.look(0).contacts == (1,) and game.look(0).memory == {}
    game.step(moves(u1=E))
    assert game.look(0).contacts == () and game.look(0).memory == {1: (0, (8, 11))}
    game.step({})
    assert game.look(0).memory == {1: (0, (8, 11))}


def test_a_match_ends_by_elimination_draw_or_time():
    duel = unit(0, 0, (5, 1), heading=90, health=45), unit(1, 1, (5, 2), heading=270, health=45)
    game = play(*duel)
    assert game.outcome is None and game.score == 0
    game.step({0: Action.attack(1)})
    assert (game.outcome.reason, game.outcome.winner, game.score) == (
        EndReason.ELIMINATION, 0, 0.5)
    with pytest.raises(ValueError, match="over"):
        game.step({})
    game = play(*duel)
    game.step({0: Action.attack(1), 1: Action.attack(0)})
    assert (game.outcome.reason, game.outcome.winner) == (EndReason.DRAW, None)
    game = play(*duel, unit(2, 1, (1, 1), DRONE), max_steps=1)
    game.step({})
    # Team 1 keeps 3 + 2 points and team 0 keeps 3, out of 8 at the start.
    assert (game.outcome.reason, game.outcome.winner, game.score) == (
        EndReason.TIME_LIMIT, 1, -0.25)


def test_states_and_catalogs_are_checked():
    with pytest.raises(StateValidationError, match="overlap"):
        play(unit(0, 0, (1, 1)), unit(1, 1, (1, 1)))
    with pytest.raises(StateValidationError, match="terrain"):
        play(unit(0, 0, (0, 0)), unit(1, 1, (1, 1)))
    with pytest.raises(ValueError, match="consecutive"):
        play(unit(0, 0, (1, 1)), unit(2, 1, (1, 2)))
    with pytest.raises(ValueError, match="capacity"):
        play(*(unit(i, 0, (1, 1 + i)) for i in range(5)))
    with pytest.raises(ValueError, match="45 degrees"):
        play(unit(0, 0, (1, 1), heading=30), unit(1, 1, (1, 2)))
    half = {**CATALOG, TANK: replace(CATALOG[TANK], damage=0.5)}
    with pytest.raises(ValueError, match="whole"):
        World(ISLAND, half, time_step=0.5, max_steps=5, capacity=4)


def test_reading_a_game_never_changes_it():
    game = play(unit(0, 0, (5, 1)), unit(1, 1, (5, 2)))
    game.units[0].health = 1
    for _ in range(3):
        game.look(0)
    assert game.units[0].health == 90 and game.tick == 0


def test_the_version_for_large_games_plays_the_same_match():
    # A capacity beyond the small version selects the large one. Scripted units ignore it.
    units = [unit(i, i % 2, (3 + i // 2 * 2, 3 if i % 2 else 12), kind)
             for i, kind in enumerate((TANK, TANK, DRONE, DRONE, SHIP, SHIP)[:4])]
    results = []
    for capacity in (4, LIMITS[0][1] // 2 + 1):
        world = World(PLAIN, CATALOG, time_step=0.5, max_steps=200, capacity=capacity)
        result, rewards, _ = world.play(units, [Brain("squad")] * 4, 5, 0)
        results.append((world.layout.side, result.ticks, rewards, list(result.kinds)))
    assert [r[0] for r in results] == [side for side, _ in LIMITS]
    assert results[0][1:] == results[1][1:]
    with pytest.raises(ValueError, match="128 cells"):
        World(PLAIN, CATALOG, time_step=0.5, max_steps=9, capacity=65)
