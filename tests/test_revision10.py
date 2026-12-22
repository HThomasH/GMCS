import json
from dataclasses import replace

import pytest

from gmcs.actions import Action, Direction
from gmcs.engine import GameEngine, PivotStatus
from gmcs.game_state import GameState, TeamState
from gmcs.replay import ReplayRecorder, parse_replay
from gmcs.session import GameSession
from gmcs.terrain import TerrainMap
from gmcs.units import UnitSpec, UnitState, UnitType


def state(*units):
    terrain = TerrainMap.from_ascii("~~~~~~~~\n" + "~......~\n" * 6 + "~~~~~~~~\n")
    tank = UnitSpec(100, 20, 1, 8, 8, 90, 1, 1)
    drone = replace(tank, damage=12, field_of_view=360)
    ship = replace(tank, damage=0, field_of_view=360)
    return GameState(terrain, {UnitType.TANK: tank, UnitType.DRONE: drone,
                               UnitType.SHIP: ship}, (TeamState(0), TeamState(1)), units)


def unit(uid, team, pos, *, orientation=0, kind=UnitType.TANK, health=100):
    return UnitState(uid, team, kind, pos, orientation, health)


def session(s, revision=10):
    return GameSession(s, seed=3, time_step=0.5, max_steps=8, rules_revision=revision)


@pytest.mark.parametrize("revision", (10, 11))
def test_pivot_consumes_action_and_allows_next_tick_retaliation(revision):
    game = session(state(unit(0, 0, (3, 3)), unit(1, 1, (3, 4), orientation=270)), revision)
    assert game.action_mask(0).pivots == (True,) * 8
    first = game.step({0: Action.pivot(Direction.E), 1: Action.attack(0)})
    assert first.event.outcomes[0] == PivotStatus.PIVOTED
    assert first.state.get_unit(0).position == (3, 3)
    assert first.state.get_unit(0).orientation == 90
    assert first.state.get_unit(1).health == 100
    assert game.report_for_unit(0).incoming_fire_direction == Direction.E
    assert game.action_mask(0).allows(Action.attack(1))
    second = game.step({0: Action.attack(1)})
    assert second.state.get_unit(1).health == 80
    assert game.report_for_unit(0).incoming_fire_direction is None
    game.reset()
    assert game.report_for_unit(0).incoming_fire_direction is None


def test_revision_9_rejects_pivot_before_transition():
    game = session(state(unit(0, 0, (3, 3)), unit(1, 1, (3, 4))), revision=9)
    assert game.action_mask(0).pivots == ()
    with pytest.raises(ValueError):
        game.step({0: Action.pivot(Direction.E)})
    assert game.tick == 0


def test_simultaneous_strongest_hit_tie_and_private_report():
    initial = state(unit(0, 0, (3, 3)),
                    unit(1, 1, (2, 3), orientation=180),
                    unit(3, 1, (3, 4), orientation=270),
                    unit(5, 1, (4, 3), kind=UnitType.DRONE))
    game = session(initial)
    result = game.step({5: Action.attack(0), 3: Action.attack(0), 1: Action.attack(0)})
    assert result.state.get_unit(0).health == 48
    assert result.event.incoming_fire_directions == {0: Direction.N}
    assert game.report_for_unit(0).incoming_fire_direction == Direction.N
    assert game.report_for_unit(1).incoming_fire_direction is None
    assert not game.action_mask(0).allows(Action.attack(3))
    game.step()
    assert game.report_for_unit(0).incoming_fire_direction is None


def test_destroyed_target_gets_no_hint_and_mutual_fire_is_simultaneous():
    initial = state(unit(0, 0, (3, 3), orientation=90, health=20),
                    unit(1, 1, (3, 4), orientation=270, health=20))
    game = GameEngine(initial, seed=3, time_step=0.5, max_steps=8, rules_revision=10)
    result = game.step({0: Action.attack(1), 1: Action.attack(0)})
    assert result.event.destroyed_unit_ids == (0, 1)
    assert not result.event.incoming_fire_directions


def test_hint_uses_post_movement_position_and_does_not_grant_visibility():
    initial = state(unit(0, 0, (3, 3), orientation=180),
                    unit(1, 1, (2, 4), orientation=180))
    game = session(initial)
    result = game.step({0: Action.move(Direction.E), 1: Action.attack(0)})
    assert result.event.incoming_fire_directions == {0: Direction.N}
    report = game.report_for_unit(0)
    assert report.incoming_fire_direction == Direction.N
    assert not any(contact.current and contact.contact.unit_id == 1 for contact in report.contacts)
    assert not game.action_mask(0).allows(Action.attack(1))


def test_zero_damage_and_dead_attackers():
    initial = state(unit(0, 0, (3, 3), orientation=90),
                    unit(1, 1, (3, 4), orientation=270, health=20),
                    unit(3, 1, (2, 3), kind=UnitType.DRONE))
    initial = replace(initial, specs={**initial.specs,
                      UnitType.DRONE: replace(initial.specs[UnitType.DRONE], damage=0)})
    game = session(initial)
    result = game.step({0: Action.attack(1), 1: Action.attack(0), 3: Action.attack(0)})
    assert result.event.destroyed_unit_ids == (1,)
    assert game.report_for_unit(0).incoming_fire_direction == Direction.E
    result = game.step({3: Action.attack(0)})
    assert not result.event.incoming_fire_directions


def test_individual_damage_wins_over_combined_weaker_hits():
    initial = state(unit(0, 0, (3, 3)),
                    unit(1, 1, (2, 4), orientation=225),
                    unit(3, 1, (4, 3), kind=UnitType.DRONE),
                    unit(5, 1, (4, 4), kind=UnitType.DRONE))
    game = session(initial)
    game.step({1: Action.attack(0), 3: Action.attack(0), 5: Action.attack(0)})
    assert game.report_for_unit(0).incoming_fire_direction == Direction.NE


def test_pivot_ignores_movement_cooldown_and_decays_it():
    initial = state(replace(unit(0, 0, (3, 3)), movement_cooldown=2),
                    unit(1, 1, (3, 4), orientation=270))
    game = session(initial)
    assert not any(game.action_mask(0).moves)
    assert game.action_mask(0).allows(Action.pivot(Direction.N))
    result = game.step({0: Action.pivot(Direction.N)})
    assert result.state.get_unit(0).movement_cooldown == 1.5


def test_revision_11_rejects_all_drone_pivots_before_the_tick():
    initial = state(
        unit(0, 0, (3, 3), kind=UnitType.DRONE),
        unit(1, 1, (3, 5), orientation=270),
        unit(2, 0, (0, 3), kind=UnitType.SHIP),
    )
    game = session(initial, revision=11)
    original_report = game.report_for_unit(0)
    assert game.action_mask(0).pivots == (False,) * 8
    assert game.action_mask(0).allows(Action.attack(1))

    for direction in Direction:
        action = Action.pivot(direction)
        assert not game.action_mask(0).allows(action)
        with pytest.raises(ValueError, match="Drone unit 0 cannot pivot"):
            game.step({0: action, 1: Action.attack(0)})
    assert game.tick == 0
    assert not game.history
    assert game.report_for_unit(0) == original_report

    valid = {0: Action.move(Direction.E), 1: Action.attack(0), 2: Action.pivot(Direction.E)}
    result = game.step(valid)
    assert result.event == session(initial, revision=11).step(valid).event
    drone = result.state.get_unit(0)
    assert (drone.position, drone.orientation, drone.health) == ((3, 4), 90, 80)
    assert game.report_for_unit(0).incoming_fire_direction == Direction.E
    ship = result.state.get_unit(2)
    assert (ship.position, ship.orientation) == ((0, 3), 90)
    assert result.event.outcomes[2] == PivotStatus.PIVOTED


def test_drone_pivot_replay_is_valid_only_under_historical_rules():
    initial = state(unit(0, 0, (3, 3), kind=UnitType.DRONE), unit(1, 1, (3, 5)))
    historical = session(initial, revision=10)
    assert historical.action_mask(0).pivots == (True,) * 8
    old = ReplayRecorder(initial, rules_revision=10)
    old.capture(initial, tick=0)
    pivoted = historical.step({0: Action.pivot(Direction.E)})
    old.capture(pivoted.state, tick=1, pivoted_unit_ids=(0,))
    recording = parse_replay(old.to_json())
    assert recording["frames"][1]["pivoted"] == ["0"]
    assert "rules_revision" not in recording

    game = session(initial, revision=11)
    new = ReplayRecorder(initial, rules_revision=11)
    new.capture(initial, tick=0)
    with pytest.raises(ValueError, match="pivot forbidden"):
        new.capture(initial, tick=1, pivoted_unit_ids=(0,))
    result = game.step({1: Action.pivot(Direction.W)})
    new.capture(result.state, tick=1, pivoted_unit_ids=(1,))
    assert parse_replay(new.to_json())["rules_revision"] == 11
    recording["rules_revision"] = 11
    with pytest.raises(ValueError, match="pivot forbidden"):
        parse_replay(json.dumps(recording))
