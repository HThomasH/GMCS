import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from gmcs.config import load_unit_setup
from gmcs.initialization import initialize_game
from gmcs.state_io import state_from_dict, state_to_dict
from gmcs.terrain import TerrainMap
from gmcs.terrain_generation import generate_map
from gmcs.units import Lifecycle, StateValidationError, UnitType

SETUP = Path(__file__).resolve().parents[1] / "configs" / "units.yaml"
HANDCRAFTED = """\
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
def specs():
    return load_unit_setup(SETUP)[0]


@pytest.fixture
def state():
    specs, composition = load_unit_setup(SETUP)
    return initialize_game(TerrainMap.from_ascii(HANDCRAFTED), specs, composition)


def test_symmetric_initialization_on_procedural_map():
    specs, composition = load_unit_setup(SETUP)
    terrain = generate_map(42)
    game = initialize_game(terrain, specs, composition)
    assert game == initialize_game(terrain, specs, composition)
    left, right = (game.units_for_team(team.team_id) for team in game.teams)
    assert len(left) == len(right) == sum(composition.values())
    assert len({unit.unit_id for unit in game.units}) == len(game.units)
    for first, second in zip(left, right, strict=True):
        assert first.unit_type == second.unit_type
        assert second.position == tuple(game.terrain.size - 1 - i for i in first.position)
        assert first.orientation == 0 and second.orientation == 180
        for unit in (first, second):
            assert unit.health == specs[unit.unit_type].health
            assert unit.attack_cooldown == unit.movement_cooldown == 0
            assert unit.lifecycle is Lifecycle.ACTIVE
            assert game.occupant_at(unit.position) is unit


def test_handcrafted_spawn_example_and_catalog_immutability(specs):
    game = initialize_game(
        TerrainMap.from_ascii(HANDCRAFTED),
        specs,
        {kind: 1 for kind in UnitType},
        positions={UnitType.TANK: [(1, 1)], UnitType.SHIP: [(0, 1)], UnitType.DRONE: [(3, 3)]},
    )
    assert [unit.position for unit in game.units_for_team(1)] == [(6, 6), (7, 6), (4, 4)]
    tank = specs.pop(UnitType.TANK)
    assert game.specs[UnitType.TANK] is tank
    with pytest.raises(FrozenInstanceError):
        tank.health = 1
    with pytest.raises(TypeError):
        game.specs[UnitType.DRONE] = tank


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("health", 0), ("damage", -1), ("attack_frequency", float("inf")),
        ("interaction_range", False), ("vision_range", float("nan")),
        ("field_of_view", 361), ("movement_speed", -1), ("point_value", 2.5),
    ],
)
def test_invalid_specs(specs, field, value):
    with pytest.raises(StateValidationError):
        replace(specs[UnitType.TANK], **{field: value})


@pytest.mark.parametrize(
    ("composition", "positions", "message"),
    [
        ({UnitType.TANK: 0}, None, "at least one"),
        ({UnitType.SHIP: True}, None, "nonnegative"),
        ({UnitType.TANK: 10_000}, None, "Cannot place"),
        ({UnitType.TANK: 1}, {UnitType.SHIP: [(0, 0)]}, "positive count"),
        ({UnitType.DRONE: 2}, {UnitType.DRONE: [(0, 0)]}, "Expected 2"),
        ({UnitType.SHIP: 1}, {UnitType.SHIP: [(1, 1)]}, "unsuitable terrain"),
        ({UnitType.TANK: 1}, {UnitType.TANK: [(0, 0)]}, "unsuitable terrain"),
        ({UnitType.DRONE: 1}, {UnitType.DRONE: [(-1, 0)]}, "outside the grid"),
        ({UnitType.DRONE: 2}, {UnitType.DRONE: [(0, 0), (7, 7)]}, "overlap"),
    ],
)
def test_rejects_invalid_team_initialization(specs, composition, positions, message):
    with pytest.raises(StateValidationError, match=message):
        initialize_game(TerrainMap.from_ascii(HANDCRAFTED), specs, composition, positions=positions)


def test_dynamic_edits_and_inspection_use_the_same_unit_records(state):
    unit = state.get_unit(0)
    position = unit.position
    unit.health = 0
    unit.lifecycle = Lifecycle.DESTROYED
    assert state.occupant_at(position) is None
    other = state.get_unit(1)
    other.position = position
    other.orientation = 90
    other.attack_cooldown = 1.5
    other.movement_cooldown = 0.75
    state.validate()
    assert state.occupant_at(position) is other
    assert unit in state.units_for_team(0)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("unit_id", 1, "Duplicate unit ID"),
        ("team_id", 99, "Unknown team"),
        ("health", 0, "Active health"),
        ("health", 101, "health"),
        ("orientation", 360, "orientation"),
        ("attack_cooldown", -1, "attack_cooldown"),
        ("lifecycle", Lifecycle.DESTROYED, "destroyed health"),
    ],
)
def test_state_validation_guards_snapshot_after_mutation(state, field, value, message):
    setattr(state.get_unit(0), field, value)
    with pytest.raises(StateValidationError, match=message):
        state_to_dict(state)


def test_json_round_trip_is_independent_and_preserves_dynamic_state(state):
    state.get_unit(0).health = 15
    state.get_unit(0).attack_cooldown = 2.25
    state.get_unit(1).lifecycle = Lifecycle.DESTROYED
    state.get_unit(1).health = 0
    snapshot = state_to_dict(state)
    restored = state_from_dict(json.loads(json.dumps(snapshot, allow_nan=False)))
    assert restored == state
    assert state_to_dict(restored) == snapshot
    assert restored.get_unit(0) is not state.get_unit(0)
    restored.get_unit(0).health = 3
    snapshot["units"][0]["position"][0] = 999
    assert state.get_unit(0).health == 15
    assert restored.get_unit(0).position == state.get_unit(0).position


def test_snapshot_preserves_authored_terrain_anchor(specs):
    terrain = TerrainMap.from_ascii(HANDCRAFTED, start=(1, 2))
    state = initialize_game(terrain, specs, {UnitType.DRONE: 1})
    assert state_from_dict(state_to_dict(state)).terrain == terrain


@pytest.mark.parametrize("version", [True, 2, None])
def test_rejects_unsupported_snapshot_schema(state, version):
    snapshot = state_to_dict(state)
    snapshot["version"] = version
    with pytest.raises(StateValidationError, match="version"):
        state_from_dict(snapshot)


def test_untrusted_snapshot_runs_game_validation(state):
    snapshot = state_to_dict(state)
    snapshot["units"][1]["position"] = snapshot["units"][0]["position"]
    with pytest.raises(StateValidationError, match="overlap"):
        state_from_dict(snapshot)


def test_invalid_unit_setup_rejected(tmp_path):
    target = tmp_path / "units.yaml"
    invalid = SETUP.read_text(encoding="utf-8").replace("health: 100", "health: -1")
    target.write_text(invalid, encoding="utf-8")
    with pytest.raises(StateValidationError, match="health"):
        load_unit_setup(target)
