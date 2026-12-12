from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from gmcs.config import load_unit_setup
from gmcs.game_state import GameState, TeamState
from gmcs.interactions import (
    InteractionStatus,
    legal_target_ids,
    resolve_interactions,
    validate_interaction,
)
from gmcs.perception import can_see_cell, has_line_of_sight, visible_unit_ids
from gmcs.state_io import state_to_dict
from gmcs.terrain import TerrainMap
from gmcs.units import Lifecycle, UnitState, UnitType

SETUP = Path(__file__).resolve().parents[1] / "configs" / "units.yaml"


@pytest.fixture
def terrain():
    return TerrainMap.from_ascii("""\
~~~~~~~~
~......~
~......~
~..^^..~
~..^^..~
~......~
~......~
~~~~~~~~
""")


@pytest.fixture
def scenario(terrain):
    specs, _ = load_unit_setup(SETUP)

    def make(*units, **stat_overrides):
        types = {kind: replace(spec, **stat_overrides) for kind, spec in specs.items()}
        return GameState(terrain, types, (TeamState(0), TeamState(1)), units)

    return make


def unit(unit_id, cell, kind=UnitType.TANK, **changes):
    return replace(UnitState(unit_id, unit_id % 2, kind, cell, 90, 20), **changes)


@pytest.mark.parametrize("kind", [UnitType.TANK, UnitType.SHIP])
def test_mountains_occlude_surface_sight_but_the_near_mountain_is_visible(terrain, kind):
    assert has_line_of_sight(terrain, (3, 0), (3, 3), kind)
    assert not has_line_of_sight(terrain, (3, 0), (3, 7), kind)
    assert has_line_of_sight(terrain, (1, 0), (1, 7), kind)
    # From (2, 3) to (3, 2), only one of the two corner flanks is a mountain.
    assert not has_line_of_sight(terrain, (2, 3), (3, 2), kind)


def test_drone_observer_sees_over_mountains_and_bounds_still_apply(terrain):
    assert has_line_of_sight(terrain, (3, 2), (3, 5), UnitType.DRONE)
    assert has_line_of_sight(terrain, (2, 3), (3, 2), UnitType.DRONE)
    with pytest.raises(IndexError):
        has_line_of_sight(terrain, (3, 2), (3, terrain.size), UnitType.DRONE)


def test_terrain_rays_are_reversible_and_rotation_invariant(terrain):
    cells = tuple(product(range(terrain.size), repeat=2))
    for origin, target in product(cells, repeat=2):
        opposite_origin = tuple(terrain.size - 1 - index for index in origin)
        opposite_target = tuple(terrain.size - 1 - index for index in target)
        clear = has_line_of_sight(terrain, origin, target, UnitType.TANK)
        assert clear == has_line_of_sight(terrain, target, origin, UnitType.TANK)
        assert clear == has_line_of_sight(terrain, opposite_origin, opposite_target, UnitType.TANK)


def test_exact_range_and_field_of_view_boundaries(terrain, scenario):
    observer = unit(0, (1, 1), UnitType.DRONE, orientation=135)
    spec = scenario(observer).specs[UnitType.DRONE]
    assert can_see_cell(terrain, observer, replace(spec, vision_range=5), (4, 5))
    assert not can_see_cell(terrain, observer, replace(spec, vision_range=4.99), (4, 5))
    assert can_see_cell(terrain, observer, replace(spec, field_of_view=90), (1, 2))
    assert not can_see_cell(terrain, observer, replace(spec, field_of_view=89), (1, 2))
    assert can_see_cell(terrain, observer, replace(spec, vision_range=0), observer.position)
    assert not can_see_cell(terrain, observer, replace(spec, vision_range=0), (1, 2))


def test_wrapped_field_of_view_and_drone_exception_preserve_direction(terrain, scenario):
    observer = unit(0, (3, 2), UnitType.DRONE, orientation=350)
    spec = replace(scenario(observer).specs[UnitType.DRONE], field_of_view=20)
    assert can_see_cell(terrain, observer, spec, (2, 2))
    assert not can_see_cell(terrain, observer, spec, (2, 3))
    assert not can_see_cell(terrain, observer, spec, (3, 5))
    assert can_see_cell(terrain, replace(observer, orientation=90), spec, (3, 5))


def test_visibility_lists_allies_and_enemies_and_ignores_units_as_blockers(scenario):
    state = scenario(
        unit(0, (1, 1)), unit(2, (1, 2)), unit(1, (1, 3)),
        unit(3, (1, 4), health=0, lifecycle=Lifecycle.DESTROYED),
    )
    assert visible_unit_ids(state, 0) == (1, 2)
    assert visible_unit_ids(state, 3) == ()
    assert legal_target_ids(state, 0, time_step=0.25) == (1,)


@pytest.mark.parametrize(
    ("defender", "stats", "expected"),
    [
        (unit(1, (1, 4)), {}, InteractionStatus.READY),
        (unit(1, (1, 5)), {}, InteractionStatus.OUT_OF_RANGE),
        (unit(1, (1, 4)), {"vision_range": 2}, InteractionStatus.NOT_VISIBLE),
        (unit(1, (3, 1)), {}, InteractionStatus.NOT_VISIBLE),
        (unit(2, (1, 2)), {}, InteractionStatus.FRIENDLY_TARGET),
        (unit(1, (1, 2), health=0, lifecycle=Lifecycle.DESTROYED), {},
         InteractionStatus.INACTIVE_TARGET),
    ],
)
def test_legal_target_queries_and_resolver_share_eligibility(scenario, defender, stats, expected):
    state = scenario(unit(0, (1, 1)), defender, **stats)
    target_id = defender.unit_id
    legal = legal_target_ids(state, 0, time_step=0.25)
    assert (target_id in legal) == (expected is InteractionStatus.READY)
    assert validate_interaction(state, 0, target_id, time_step=0.25) is expected
    result = resolve_interactions(state, {0: target_id}, time_step=0.25)
    assert result.outcomes[0] is (
        InteractionStatus.HIT if expected is InteractionStatus.READY else expected
    )


def test_occlusion_exception_applies_to_the_observer_not_the_target(scenario):
    target = unit(1, (3, 5), UnitType.DRONE)
    tank = scenario(unit(0, (3, 2)), target, interaction_range=4)
    drone = scenario(unit(0, (3, 2), UnitType.DRONE), target, interaction_range=4)
    assert legal_target_ids(tank, 0, time_step=0.25) == ()
    assert legal_target_ids(drone, 0, time_step=0.25) == (1,)


def test_cooldown_boundary_rejected_and_partial_step_carries_over(scenario):
    attacker = unit(0, (1, 1), attack_cooldown=0.25, movement_cooldown=0.75)
    state = scenario(attacker, unit(1, (1, 2)), attack_frequency=2, damage=4)
    waiting = resolve_interactions(state, {0: 1}, time_step=0.25)
    assert waiting.outcomes[0] is InteractionStatus.COOLDOWN
    assert waiting.state.get_unit(0).attack_cooldown == 0
    assert waiting.state.get_unit(1).health == 20
    hit = resolve_interactions(waiting.state, {0: 1}, time_step=0.25)
    assert hit.outcomes[0] is InteractionStatus.HIT
    assert hit.state.get_unit(0).attack_cooldown == 0.25
    assert hit.state.get_unit(0).movement_cooldown == 0.75
    assert hit.state.get_unit(1).health == 16
    partial = scenario(replace(attacker, attack_cooldown=0.125), unit(1, (1, 2)),
                       attack_frequency=2)
    result = resolve_interactions(partial, {0: 1}, time_step=0.25)
    assert result.state.get_unit(0).attack_cooldown == 0.375


def test_damage_uses_snapshot_allows_mutual_destruction_and_accumulates(scenario):
    state = scenario(
        unit(0, (1, 1)), unit(1, (1, 2), health=40), unit(2, (1, 3)),
        field_of_view=360,
    )
    original = state_to_dict(state)
    attacks = {0: 1, 1: 0, 2: 1}
    result = resolve_interactions(state, attacks, time_step=0.25)
    reversed_result = resolve_interactions(
        replace(state, units=state.units[::-1]),
        dict(reversed(list(attacks.items()))),
        time_step=0.25,
    )
    assert result == reversed_result
    assert set(result.outcomes.values()) == {InteractionStatus.HIT}
    for unit_id in (0, 1):
        dead = result.state.get_unit(unit_id)
        assert dead.lifecycle is Lifecycle.DESTROYED and dead.health == 0
        assert result.state.occupant_at(dead.position) is None
    assert result.state.get_unit(2).health == 20
    assert state_to_dict(state) == original


def test_invalid_proposals_do_not_damage_targets_and_waiting_cooldowns_elapsed(scenario):
    state = scenario(
        unit(0, (1, 1), attack_cooldown=0.1), unit(1, (1, 2), attack_cooldown=0.5),
        unit(2, (1, 3), health=0, lifecycle=Lifecycle.DESTROYED),
    )
    result = resolve_interactions(state, {0: True, 2: 1, 99: 1}, time_step=0.25)
    assert dict(result.outcomes) == {
        0: InteractionStatus.UNKNOWN_TARGET, 2: InteractionStatus.INACTIVE_ATTACKER,
        99: InteractionStatus.UNKNOWN_ATTACKER,
    }
    assert result.state.get_unit(0).attack_cooldown == 0
    assert result.state.get_unit(1).attack_cooldown == 0.25
    assert result.state.get_unit(1).health == 20


def test_zero_damage_consumes_cooldown_and_zero_range_excludes_adjacent_enemies(scenario):
    pair = unit(0, (1, 1)), unit(1, (1, 2))
    empty_range = scenario(*pair, interaction_range=0)
    assert legal_target_ids(empty_range, 0, time_step=0.25) == ()
    state = scenario(*pair, damage=0)
    result = resolve_interactions(state, {0: 1}, time_step=0.25)
    assert result.outcomes[0] is InteractionStatus.HIT
    assert result.state.get_unit(1).health == 20
    assert result.state.get_unit(0).attack_cooldown == 1.75
