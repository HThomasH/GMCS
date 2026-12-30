from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from gmcs.config import load_unit_setup
from gmcs.initialization import initialize_game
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
def test_validation_covers_edited_units(state, field, value, message):
    setattr(state.get_unit(0), field, value)
    with pytest.raises(StateValidationError, match=message):
        state.validate()


def test_invalid_unit_setup_rejected(tmp_path):
    target = tmp_path / "units.yaml"
    invalid = SETUP.read_text(encoding="utf-8").replace("health: 100", "health: -1")
    target.write_text(invalid, encoding="utf-8")
    with pytest.raises(StateValidationError, match="health"):
        load_unit_setup(target)


def test_groups_start_around_their_cell_and_leave_the_other_half_free(specs):
    # Two groups of one tank and one drone. Each unit takes the free cell nearest to its group's.
    terrain = TerrainMap.from_ascii(HANDCRAFTED)
    pair = {UnitType.TANK: 2, UnitType.DRONE: 2}
    game = initialize_game(terrain, specs, pair, groups=[(1, 1), (1, 4)])
    first, second = (game.units_for_team(team) for team in (0, 1))
    assert [u.unit_type for u in first] == [UnitType.TANK] * 2 + [UnitType.DRONE] * 2
    for unit, corner in zip(first, ((1, 1), (1, 4)) * 2):
        assert sum(abs(a - b) for a, b in zip(unit.position, corner)) <= 2
    assert len({u.position for u in game.units}) == 8
    assert [u.position for u in second] == [
        tuple(terrain.size - 1 - i for i in u.position) for u in first]
    with pytest.raises(StateValidationError, match="split equally"):
        initialize_game(terrain, specs, {UnitType.TANK: 3}, groups=[(1, 1), (1, 4)])
    with pytest.raises(StateValidationError, match="not both"):
        initialize_game(terrain, specs, pair, groups=[(1, 1)], positions={})
