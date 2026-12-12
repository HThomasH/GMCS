from dataclasses import replace
from math import sqrt
from pathlib import Path

import pytest
import yaml
from numpy.random import default_rng

from gmcs.config import load_config, load_unit_setup
from gmcs.game_state import GameState, TeamState
from gmcs.movement import Direction, MoveStatus, plan_move, resolve_movement, validate_move
from gmcs.state_io import state_to_dict
from gmcs.terrain import TerrainMap
from gmcs.units import Lifecycle, UnitState, UnitType

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TERRAIN = """\
~~~~~~~~
~......~
~......~
~..^^..~
~..^^..~
~......~
~......~
~~~~~~~~
"""


@pytest.fixture
def make_state():
    terrain = TerrainMap.from_ascii(TERRAIN)
    specs, _ = load_unit_setup(CONFIGS / "units.yaml")

    def build(*units, **changes):
        return GameState(
            terrain, changes.get("specs", specs), (TeamState(0), TeamState(1)), units,
        )

    return build


def unit(unit_id, cell, kind=UnitType.TANK, **changes):
    return replace(UnitState(unit_id, unit_id % 2, kind, cell, 0, 40), **changes)


@pytest.mark.parametrize(
    ("direction", "destination", "heading"),
    [
        (Direction.N, (1, 2), 0), (Direction.NE, (1, 3), 45),
        (Direction.E, (2, 3), 90), (Direction.SE, (3, 3), 135),
        (Direction.S, (3, 2), 180), (Direction.SW, (3, 1), 225),
        (Direction.W, (2, 1), 270), (Direction.NW, (1, 1), 315),
    ],
)
def test_geometry(direction, destination, heading):
    plan = plan_move((2, 2), direction)
    assert plan.destination == destination
    assert plan.heading == heading
    assert plan.distance == (sqrt(2) if heading % 90 else 1)


@pytest.mark.parametrize(
    ("kind", "origin", "direction", "expected"),
    [
        (UnitType.SHIP, (0, 0), "n", MoveStatus.OUT_OF_BOUNDS),
        (UnitType.TANK, (1, 1), "n", MoveStatus.IMPASSABLE),
        (UnitType.TANK, (2, 2), "se", MoveStatus.IMPASSABLE),
        (UnitType.TANK, (2, 3), "sw", MoveStatus.CORNER_BLOCKED),
        (UnitType.SHIP, (0, 1), "s", MoveStatus.IMPASSABLE),
        (UnitType.SHIP, (0, 1), "sw", MoveStatus.CORNER_BLOCKED),
        (UnitType.DRONE, (2, 3), "se", MoveStatus.MOVED),
        (UnitType.DRONE, (2, 3), "east twice", MoveStatus.INVALID_DIRECTION),
    ],
)
def test_validation_and_execution_agree(make_state, kind, origin, direction, expected):
    state = make_state(unit(0, origin, kind))
    check = validate_move(state, 0, direction, time_step=0.25)
    assert check is (MoveStatus.READY if expected is MoveStatus.MOVED else expected)
    result = resolve_movement(state, {0: direction}, default_rng(0), time_step=0.25)
    assert result.outcomes[0] is expected
    new = result.state.get_unit(0)
    expected_position = (
        plan_move(origin, direction).destination if expected is MoveStatus.MOVED else origin
    )
    assert new.position == expected_position
    assert state.get_unit(0).position == origin


def test_durations_cooldowns_and_state_are_independent(make_state):
    state = make_state(
        unit(0, (1, 1), attack_cooldown=1.5),
        unit(1, (5, 5), movement_cooldown=0.125),
        unit(2, (0, 2), UnitType.SHIP),
    )
    before = state_to_dict(state)
    result = resolve_movement(state, {0: "e", 1: "se", 2: "e"}, default_rng(0), time_step=0.25)
    first, second, third = result.state.units
    assert first.movement_cooldown == 0.75
    assert second.movement_cooldown == pytest.approx(sqrt(2) - 0.125)
    assert third.movement_cooldown == 0.25
    assert first.attack_cooldown == 1.5
    assert second.orientation == 135
    assert state_to_dict(state) == before
    first.health -= 1
    assert state.get_unit(0).health == 40


def test_waits_invalid_and_destroyed_units(make_state):
    state = make_state(
        unit(0, (1, 1), movement_cooldown=0.25),
        unit(1, (1, 2), health=0, lifecycle=Lifecycle.DESTROYED),
        unit(2, (5, 5), movement_cooldown=0.1),
    )
    rng = default_rng(0)
    result = resolve_movement(state, {0: "e", 1: "e", 99: "e"}, rng, time_step=0.25)
    assert dict(result.outcomes) == {
        0: MoveStatus.COOLDOWN, 1: MoveStatus.INACTIVE, 99: MoveStatus.UNKNOWN_UNIT,
    }
    assert all(unit.movement_cooldown == 0 for unit in result.state.units)
    next_result = resolve_movement(result.state, {0: "e"}, rng, time_step=0.25)
    assert next_result.state.occupant_at((1, 2)).unit_id == 0


@pytest.mark.parametrize(("speed", "steps"), [(0, 0), (1, 4), (2, 8), (3, 12)])
def test_continuous_proposals_track_speed_under_fixed_time_steps(make_state, speed, steps):
    state = make_state(unit(0, (1, 1)))
    specs = dict(state.specs)
    specs[UnitType.TANK] = replace(specs[UnitType.TANK], movement_speed=speed)
    state = replace(state, specs=specs)
    rng = default_rng(1)
    traveled = 0
    for _ in range(16):
        direction = "e" if state.get_unit(0).position == (1, 1) else "w"
        result = resolve_movement(state, {0: direction}, rng, time_step=0.25)
        if speed == 0:
            assert result.outcomes[0] is MoveStatus.IMMOBILE
        traveled += result.outcomes[0] is MoveStatus.MOVED
        state = result.state
    assert traveled == steps


def test_chain_can_follow_into_vacancy_and_exchange(make_state):
    state = make_state(unit(0, (1, 1)), unit(1, (1, 2)), unit(2, (1, 3)))
    rng = default_rng(9)
    before = rng.bit_generator.state
    result = resolve_movement(state, {0: "e", 1: "e", 2: "e"}, rng, time_step=0.25)
    assert [unit.position for unit in result.state.units] == [(1, 2), (1, 3), (1, 4)]
    swap = resolve_movement(state, {0: "e", 1: "w"}, rng, time_step=0.25)
    assert [unit.position for unit in swap.state.units] == [(1, 2), (1, 1), (1, 3)]
    assert rng.bit_generator.state == before


def test_chain_with_stationary_or_invalid_tail_does_not_move_or_draw(make_state):
    state = make_state(
        unit(0, (1, 1)), unit(1, (1, 2)), unit(2, (1, 3)), unit(3, (2, 3)),
    )
    rng = default_rng(8)
    before = rng.bit_generator.state
    result = resolve_movement(state, {0: "e", 1: "e", 2: "n", 3: "n"}, rng, time_step=0.25)
    assert dict(result.outcomes) == {
        0: MoveStatus.OCCUPIED, 1: MoveStatus.OCCUPIED,
        2: MoveStatus.IMPASSABLE, 3: MoveStatus.OCCUPIED,
    }
    assert result.state == state
    assert rng.bit_generator.state == before


def test_cycle_is_preserved_when_an_outside_unit_targets_it(make_state):
    state = make_state(
        unit(0, (1, 1)), unit(1, (1, 2)), unit(2, (2, 2)), unit(3, (2, 1)),
    )
    rng = default_rng(5)
    before = rng.bit_generator.state
    result = resolve_movement(state, {0: "e", 1: "s", 2: "nw", 3: "n"}, rng, time_step=0.25)
    assert [unit.position for unit in result.state.units] == [(1, 2), (2, 2), (1, 1), (2, 1)]
    assert result.outcomes[3] is MoveStatus.CONTEST_LOST
    assert rng.bit_generator.state == before


def test_diagonal_crossings_with_distinct_end_cells_are_allowed(make_state):
    state = make_state(unit(0, (1, 1)), unit(1, (1, 2)))
    result = resolve_movement(state, {0: "se", 1: "sw"}, default_rng(0), time_step=0.25)
    assert [unit.position for unit in result.state.units] == [(2, 2), (2, 1)]


def test_reproducible_contests_resolve_only_the_winning_branches(make_state):
    state = make_state(
        unit(0, (1, 1)), unit(1, (1, 2)), unit(2, (2, 2)), unit(3, (2, 1)), unit(4, (2, 3)),
        unit(5, (5, 4)), unit(6, (5, 6)),
    )
    proposals = {0: "e", 1: "e", 2: "n", 3: "n", 4: "w", 5: "e", 6: "w"}
    different_winners = set()
    for seed in range(12):
        first_rng, second_rng = default_rng(seed), default_rng(seed)
        first = resolve_movement(state, proposals, first_rng, time_step=0.25)
        second = resolve_movement(
            replace(state, units=state.units[::-1]),
            dict(reversed(list(proposals.items()))), second_rng, time_step=0.25,
        )
        assert first.outcomes == second.outcomes
        assert first.state == second.state
        assert first_rng.bit_generator.state == second_rng.bit_generator.state
        contenders = [i for i in (0, 2) if first.outcomes[i] is MoveStatus.MOVED]
        assert len(contenders) == 1
        winner = contenders[0]
        different_winners.add(winner)
        follower, blocked = (3, 4) if winner == 0 else (4, 3)
        assert first.outcomes[follower] is MoveStatus.MOVED
        assert first.outcomes[blocked] is MoveStatus.OCCUPIED
        assert first.outcomes[2 - winner] is MoveStatus.CONTEST_LOST
    assert different_winners == {0, 2}


@pytest.mark.parametrize("time_step", [0, -1, True, float("inf"), float("nan")])
def test_invalid_time_step_rejected_by_yaml_and_resolver(make_state, tmp_path, time_step):
    source = yaml.safe_load((CONFIGS / "terrain.yaml").read_text(encoding="utf-8"))
    source["game"]["time_step"] = time_step
    path = tmp_path / "terrain.yaml"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")
    with pytest.raises(ValueError, match="time_step"):
        load_config(path)
    with pytest.raises(ValueError, match="time_step"):
        resolve_movement(make_state(), {}, default_rng(0), time_step=time_step)


def test_time_step_can_be_overridden_in_experiment_yaml(tmp_path):
    source = (CONFIGS / "terrain.yaml").read_text(encoding="utf-8")
    path = tmp_path / "terrain.yaml"
    path.write_text(source.replace("time_step: 0.25", "time_step: 0.125"), encoding="utf-8")
    assert load_config(path).game.time_step == 0.125
