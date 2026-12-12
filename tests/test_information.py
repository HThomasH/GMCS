from copy import deepcopy
from dataclasses import fields, is_dataclass, replace

import pytest
from numpy.random import default_rng

from gmcs.communication import Controller, Instruction
from gmcs.engine import Action
from gmcs.game_state import GameState, TeamState
from gmcs.goals import Goal
from gmcs.information import InformationProjector
from gmcs.movement import Direction
from gmcs.session import GameSession
from gmcs.terrain import TerrainMap
from gmcs.units import Lifecycle, UnitSpec, UnitState, UnitType


@pytest.fixture
def scenario():
    terrain = TerrainMap.from_ascii("""\
~~~~~~~~
~......~
~......~
~......~
~......~
~......~
~......~
~~~~~~~~
""")
    spec = UnitSpec(20, 20, 2, 1, 2, 360, 2, 0)

    def build(*units):
        return GameState(
            terrain, dict.fromkeys(UnitType, spec), (TeamState(0), TeamState(1)), units,
        )

    return build


def unit(unit_id, team_id, cell, **changes):
    return replace(UnitState(unit_id, team_id, UnitType.TANK, cell, 90, 20), **changes)


def session(initial, **communications):
    return GameSession(initial, seed=4, time_step=1.0, max_steps=10, **communications)


def cell_visible(report, row, column):
    return bool(report.visible_cells[row * report.terrain.size + column])


def test_hidden_enemy_id_position_health_and_destruction_cannot_change_report(scenario):
    observer = unit(0, 0, (1, 1))
    sentinel = unit(2, 1, (6, 6))
    variants = [
        unit(3, 1, (1, 5)),
        unit(83, 1, (1, 5)),
        unit(3, 1, (1, 6)),
        unit(3, 1, (1, 5), health=1),
        unit(3, 1, (1, 5), health=0, lifecycle=Lifecycle.DESTROYED),
    ]
    reports = [
        session(scenario(observer, sentinel, hidden)).report_for_unit(0)
        for hidden in variants
    ]
    expected = reports[0]
    assert reports == [expected] * len(variants)
    assert dict(expected.initial_opponent_composition)["tank"] == 2
    assert expected.contacts == ()
    assert cell_visible(expected, 1, 2)  # Known empty.
    assert not cell_visible(expected, 1, 5)  # Occupancy unknown.


def test_hidden_changes_do_not_update_last_sighting_or_initial_composition(scenario):
    observer = unit(0, 0, (1, 1))
    sentinel = unit(2, 1, (6, 6))
    initial = scenario(observer, unit(1, 1, (1, 3)), sentinel)
    reports = []
    for hidden in (
        unit(1, 1, (1, 5), health=5),
        unit(1, 1, (1, 6), health=0, lifecycle=Lifecycle.DESTROYED),
    ):
        projector = InformationProjector()
        projector.reset(initial)
        first = projector.capture(initial, 0)[0]
        updated = projector.capture(scenario(observer, hidden, sentinel), 1)[0]
        assert updated.initial_opponent_composition == first.initial_opponent_composition
        assert dict(updated.initial_opponent_composition) == {"tank": 2, "ship": 0, "drone": 0}
        (last_seen,) = updated.contacts
        assert last_seen.contact == first.contacts[0].contact
        assert last_seen.contact.health == 20
        assert last_seen.observed_tick == 0
        assert not last_seen.current
        reports.append(updated)
    assert reports[0] == reports[1]


def test_unqueried_tick_updates_memory_reappearance_replaces_it_and_reset_clears_it(scenario):
    game = session(scenario(unit(0, 0, (1, 1)), unit(1, 1, (1, 4))))
    assert game.report_for_unit(0).contacts == ()
    game.step({1: Action.move(Direction.W)})
    game.step({1: Action.move(Direction.E)})

    report = game.report_for_unit(0)
    assert report.tick == 2
    (memory,) = report.contacts
    assert not memory.current
    assert memory.current_contact is None
    assert memory.observed_tick == 1
    assert memory.contact.unit_id == 1
    assert memory.contact.position == (1, 3)
    assert cell_visible(report, 1, 3)  # Previously occupied and now known empty.
    assert not cell_visible(report, 1, 4)  # The enemy's actual location is unknown.

    game.step({1: Action.move(Direction.W)})
    (reappeared,) = game.report_for_unit(0).contacts
    assert reappeared.current
    assert reappeared.current_contact == reappeared.contact
    assert reappeared.observed_tick == 3
    assert reappeared.contact.position == (1, 3)
    assert not memory.current and memory.observed_tick == 1

    game.reset()
    assert game.report_for_unit(0).tick == 0
    assert game.report_for_unit(0).contacts == ()


def test_controller_gets_raw_same_tick_reports_and_direct_instructions(scenario):
    initial = scenario(
        unit(0, 0, (1, 1)), unit(1, 0, (6, 4)), unit(2, 1, (6, 6)), unit(3, 1, (1, 3)),
    )
    game = session(initial, controllers=(Controller(10, 0),), assignments={0: 10, 1: 10})
    goal = (1, 2)
    parameters = (("avoid_water", True), ("speed", 0.75))
    game.step()
    instructions = game.decide_controller(
        10,
        lambda _report, _rng: {0: Instruction(goal=goal, parameters=parameters)},
        default_rng(97),
    )
    for recipient, instruction in instructions.items():
        game.set_instruction(10, recipient, instruction)
    first = game.report_for_unit(0)
    second = game.report_for_unit(1)
    report = game.report_for_controller(10)

    assert report.tick == first.tick == second.tick == 1
    assert report.unit_reports == (first, second)
    assert first.goal == Goal.goto(2, 1)
    assert first.parameters == parameters
    assert second.goal is None
    assert dict(report.subordinate_parameters)[0] == parameters
    assert tuple(memory.contact.unit_id for memory in first.contacts if memory.current) == (3,)
    assert tuple(memory.contact.unit_id for memory in second.contacts if memory.current) == (2,)

    def subordinate_policy(report, _rng):
        assert report.tick == 1
        assert report == first
        return Action.move(Direction.E)

    selected = game.decide_unit(0, subordinate_policy, default_rng(97))
    assert selected == Action.move(Direction.E)
    game.step({0: selected})
    assert game.report_for_unit(0).goal == Goal.goto(2, 1)
    assert game.report_for_unit(0).parameters == parameters
    game.set_instruction(10, 0, Instruction())
    assert game.report_for_unit(0).goal is None
    assert game.report_for_unit(0).parameters == ()
    game.set_instruction(10, 0, Instruction(goal=goal, parameters=parameters))
    game.reset()
    assert game.report_for_unit(0).goal is None
    assert game.report_for_unit(0).parameters == ()


def test_peer_wrong_parent_and_cross_team_instruction_routes_are_rejected(scenario):
    initial = scenario(unit(0, 0, (1, 1)), unit(1, 0, (1, 2)), unit(2, 1, (6, 6)))
    controllers = (Controller(10, 0), Controller(11, 0), Controller(12, 1))
    game = session(initial, controllers=controllers, assignments={0: 10, 1: 11, 2: 12})
    instruction = Instruction(goal=(1, 3))

    for sender in (1, 11, 12):
        with pytest.raises(PermissionError):
            game.set_instruction(sender, 0, instruction)
    with pytest.raises(KeyError):
        game.report_for_controller(1)
    with pytest.raises(ValueError):
        session(initial, controllers=controllers, assignments={0: 12})
    assert game.report_for_unit(0).goal is None
    (subordinate_report,) = game.report_for_controller(10).unit_reports
    assert subordinate_report.own_unit.unit_id == 0


def test_controller_cannot_choose_actions_or_goals_for_other_units(scenario):
    initial = scenario(unit(0, 0, (1, 1)), unit(1, 0, (1, 2)), unit(2, 1, (6, 6)))
    controllers = (Controller(10, 0), Controller(11, 0), Controller(12, 1))
    game = session(initial, controllers=controllers, assignments={0: 10, 1: 11, 2: 12})
    rng = default_rng(97)
    for recipient in (1, 2):
        for choice in (Action.idle(), Instruction(goal=(1, 3))):
            with pytest.raises(PermissionError):
                game.decide_controller(10, lambda _report, _rng: {recipient: choice}, rng)
    assert game.decide_controller(10, lambda _report, _rng: {0: Action.idle()}, rng) == {
        0: Action.idle(),
    }


def test_destroyed_subordinate_is_inspectable_but_cannot_participate(scenario):
    initial = scenario(unit(0, 0, (1, 1)), unit(1, 1, (1, 2)), unit(2, 0, (6, 6)))
    game = session(initial, controllers=(Controller(10, 0),), assignments={0: 10})
    game.step({1: Action.attack(0)})
    report = game.report_for_unit(0)
    assert report.own_unit.lifecycle == "destroyed"
    assert not any(report.visible_cells)
    (memory,) = report.contacts
    assert memory.observed_tick == 0
    assert memory.current_contact is None
    assert game.report_for_controller(10).unit_reports == (report,)

    def forbidden_policy(_report, _rng):
        pytest.fail("A destroyed unit was dispatched to its policy")

    rng = default_rng(97)
    with pytest.raises(ValueError):
        game.decide_unit(0, forbidden_policy, rng)
    with pytest.raises(ValueError):
        game.decide_controller(10, lambda _report, _rng: {0: Action.idle()}, rng)


def assert_data_values(value):
    if type(value) in (bool, int, float, str, bytes, type(None)):
        return
    if type(value) is tuple:
        for item in value:
            assert_data_values(item)
        return
    assert is_dataclass(value)
    assert type(value).__module__ in {"gmcs.observations", "gmcs.communication"}
    for field in fields(value):
        assert_data_values(getattr(value, field.name))


def test_dispatch_passes_detached_values_and_policy_mutations_cannot_change_game(scenario):
    initial = scenario(unit(0, 0, (1, 1)), unit(1, 1, (1, 3)))
    game = session(initial, controllers=(Controller(10, 0),), assignments={0: 10})
    unit_before = deepcopy(game.report_for_unit(0))
    controller_before = deepcopy(game.report_for_controller(10))
    rng = default_rng(97)
    result = Action.idle()

    def unit_policy(report, received_rng):
        assert received_rng is rng
        assert report == unit_before
        assert_data_values(report)
        # Bypass frozen dataclass safeguards to check that nested data is also detached.
        object.__setattr__(report.own_unit, "health", -100)
        object.__setattr__(report.terrain, "size", 0)
        object.__setattr__(report.contacts[0].contact, "position", (0, 0))
        return result

    def controller_policy(report, received_rng):
        assert received_rng is rng
        assert report == controller_before
        assert_data_values(report)
        object.__setattr__(report.unit_reports[0].own_unit, "position", (0, 0))
        object.__setattr__(report, "unit_reports", ())
        return {}

    assert game.decide_unit(0, unit_policy, rng) == result
    assert game.decide_controller(10, controller_policy, rng) == {}
    assert game.report_for_unit(0) == unit_before
    assert game.report_for_controller(10) == controller_before
    after = game.step({0: result}).state
    assert after == initial


def test_dispatch_rejects_host_objects_in_place_of_rng(scenario):
    initial = scenario(unit(0, 0, (1, 1)), unit(1, 1, (1, 3)))
    game = session(initial, controllers=(Controller(10, 0),), assignments={0: 10})

    def forbidden_policy(_report, _rng):
        pytest.fail("A host object reached a policy callback")

    for wrong_rng in (initial, game):
        with pytest.raises(ValueError):
            game.decide_unit(0, forbidden_policy, wrong_rng)
        with pytest.raises(ValueError):
            game.decide_controller(10, forbidden_policy, wrong_rng)
