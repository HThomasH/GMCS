from copy import deepcopy
from dataclasses import replace

import pytest
from numpy.random import default_rng

from gmcs.actions import Action, Direction
from gmcs.communication import Controller, Instruction
from gmcs.game_state import GameState, TeamState
from gmcs.goals import Goal, GoalKind
from gmcs.interactions import InteractionStatus, legal_target_ids
from gmcs.movement import MoveStatus, validate_move
from gmcs.policies import UnitPolicies
from gmcs.session import GameSession
from gmcs.terrain import TerrainMap
from gmcs.units import Lifecycle, UnitSpec, UnitState, UnitType


@pytest.fixture
def initial():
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
    spec = UnitSpec(20, 20, 2, 1, 1.5, 360, 2, 1)
    return GameState(
        terrain, dict.fromkeys(UnitType, spec), (TeamState(0), TeamState(1)),
        (
            UnitState(0, 0, UnitType.TANK, (1, 1), 90, 20),
            UnitState(1, 0, UnitType.TANK, (1, 2), 90, 20),
            UnitState(2, 1, UnitType.TANK, (2, 1), 180, 20),
            UnitState(3, 1, UnitType.TANK, (6, 6), 270, 20),
        ),
    )


def new_session(state, **kwargs):
    return GameSession(state, seed=7, time_step=1.0, max_steps=4, **kwargs)


def test_same_type_bundle_executes_autonomous_and_centralized_goals(initial):
    local = new_session(initial)
    central = new_session(initial, controllers=(Controller(10, 0),), assignments={0: 10, 1: 10})
    rng = default_rng(30)
    local_goals = []
    seen = []

    def select_goal(inputs, _rng):
        assert inputs.report.goal is None
        local_goals.append(inputs.report.own_unit.unit_id)
        row, column = inputs.report.own_unit.position
        return Goal.goto(column + 1, row)

    def movement(inputs, _rng):
        seen.append((inputs.report.own_unit.unit_id, inputs.report.contacts))
        assert Direction.E in inputs.mask.directions
        return Direction.E

    def controller(report, _rng):
        assert [unit.own_unit.unit_id for unit in report.unit_reports] == [0, 1]
        assert all(memory.contact.unit_id != 3 for unit in report.unit_reports
                   for memory in unit.contacts)
        return {0: Instruction(Goal.goto(2, 1)), 1: Instruction(Goal.goto(3, 1))}

    policies = {UnitType.TANK: UnitPolicies(
        select_goal, movement, lambda *_: None, lambda _, move, _target, _rng: Action.move(move),
    )}
    central.assign_goals(10, controller, rng)
    expected = {unit_id: local.decide_unit_action(unit_id, policies, rng) for unit_id in (0, 1)}
    actual = {unit_id: central.decide_unit_action(unit_id, policies, rng) for unit_id in (0, 1)}
    assert actual == expected == {0: Action.move(Direction.E), 1: Action.move(Direction.E)}
    assert local_goals == [0, 1]
    assert seen[:2] == seen[2:]
    assert seen[0][1] != seen[1][1]
    assert central.step(actual) == local.step(expected)
    assert central.report_for_unit(0).goal == Goal.goto(2, 1)
    central.reset()
    assert central.report_for_unit(0).goal is None


def test_masks_follow_tick_start_rules_and_exclude_hidden_and_historical_contacts(initial):
    game = new_session(initial)
    hidden = replace(initial, units=(*initial.units[:3], replace(initial.units[3], unit_id=50)))
    other = new_session(hidden)
    mask = game.action_mask(0)
    assert mask == other.action_mask(0)
    assert mask.kinds == (True, True, True)
    assert mask.target_ids == (1, 2)
    assert mask.attacks == (False, True)
    assert mask.targets == legal_target_ids(initial, 0, time_step=1.0) == (2,)
    assert mask.directions == tuple(
        direction for direction in Direction
        if validate_move(initial, 0, direction, time_step=1.0) is MoveStatus.READY
    )
    assert Direction.E in mask.directions  # Present occupant may move this tick.

    game.step({2: Action.move(Direction.S)})
    history = game.report_for_unit(0).contacts
    assert any(item.contact.unit_id == 2 and not item.current for item in history)
    assert game.action_mask(0).target_ids == (1,)
    assert game.action_mask(0).targets == ()

    waiting = replace(initial, units=(
        replace(initial.units[0], movement_cooldown=1, attack_cooldown=1), *initial.units[1:],
    ))
    assert new_session(waiting).action_mask(0).kinds == (False, False, True)


@pytest.mark.parametrize("goal", [Goal.hold(), Goal.goto(1, 1)])
def test_hold_and_arrival_disable_movement_but_allow_attack(initial, goal):
    game = new_session(initial)

    def movement(*_):
        pytest.fail("Movement was requested despite the goal restriction")

    def target(inputs, _rng):
        assert inputs.report.goal == goal
        assert inputs.mask.kinds == (False, True, True)
        return 2

    policies = {UnitType.TANK: UnitPolicies(
        lambda *_: goal, movement, target, lambda _, _move, enemy, _rng: Action.attack(enemy),
    )}
    assert game.decide_unit_action(0, policies, default_rng(30)) == Action.attack(2)


def test_controller_assignment_is_atomic_and_unassigned_subordinate_holds(initial):
    game = new_session(initial, controllers=(Controller(10, 0),), assignments={0: 10, 1: 10})
    rng = default_rng(30)
    with pytest.raises(ValueError, match="inside the map"):
        game.assign_goals(10, lambda *_: {
            0: Instruction(Goal.goto(2, 1)), 1: Instruction(Goal.goto(8, 1)),
        }, rng)
    assert game.report_for_unit(0).goal is None
    with pytest.raises(PermissionError):
        game.assign_goals(10, lambda *_: {2: Instruction(Goal.hold())}, rng)

    def forbidden(*_):
        pytest.fail("A subordinate holding position selected a destination or movement")

    def idle(inputs, move, _target, _rng):
        assert move is None
        assert inputs.report.goal.kind is GoalKind.HOLD
        return Action.idle()

    policies = {UnitType.TANK: UnitPolicies(forbidden, forbidden, lambda *_: None, idle)}
    assert game.decide_unit_action(0, policies, rng) == Action.idle()


def test_policy_outputs_and_detached_inputs_are_validated(initial):
    game = new_session(initial)
    rng = default_rng(30)

    def movement(inputs, _rng):
        object.__setattr__(inputs.report.own_unit, "health", -1)
        return Direction.E

    def target(inputs, _rng):
        assert inputs.report.own_unit.health == 20
        return 2

    base = UnitPolicies(lambda *_: Goal.goto(2, 1), movement, target, lambda *_: Action.idle())
    with pytest.raises(ValueError, match="direction enabled"):
        game.decide_unit_action(0, {UnitType.TANK: replace(base, movement=lambda *_: Direction.N)},
                                rng)
    with pytest.raises(ValueError, match="target enabled"):
        game.decide_unit_action(0, {UnitType.TANK: replace(base, target=lambda *_: 3)}, rng)
    with pytest.raises(ValueError, match="available proposal"):
        game.decide_unit_action(
            0, {UnitType.TANK: replace(base, action=lambda *_: Action.attack(1))}, rng,
        )
    assert game.decide_unit_action(0, {UnitType.TANK: base}, rng) == Action.idle()
    assert game.report_for_unit(0).own_unit.health == 20
    assert game.tick == 0


@pytest.mark.parametrize("with_spotter", [False, True])
def test_hidden_target_cannot_be_chosen_through_any_policy_interface(initial, with_spotter):
    spec = UnitSpec(100, 20, 1, 1, 1, 360, 2, 1)
    attacker = UnitState(0, 0, UnitType.TANK, (2, 2), 90, 100)
    enemy = UnitState(2, 1, UnitType.TANK, (2, 4), 270, 100)
    spotter = UnitState(1, 0, UnitType.TANK, (3, 4), 0, 100)
    units = (attacker, spotter, enemy) if with_spotter else (attacker, enemy)
    initial = replace(initial, specs=dict.fromkeys(UnitType, spec), units=units)
    local = new_session(initial)
    controlled = new_session(
        initial, controllers=(Controller(10, 0),),
        assignments={unit.unit_id: 10 for unit in units if unit.team_id == 0},
    )
    rng = default_rng(30)
    guess = Action.attack(2)
    assert 2 not in local.action_mask(0).target_ids
    with pytest.raises(ValueError, match="tick-start mask"):
        local.decide_unit(0, lambda *_: guess, rng)

    def controller(report, _rng):
        assert any(
            memory.current and memory.contact.unit_id == 2
            for unit_report in report.unit_reports for memory in unit_report.contacts
        ) == with_spotter
        return {0: guess}

    with pytest.raises(ValueError, match="tick-start mask"):
        controlled.decide_controller(10, controller, rng)
    if with_spotter:
        assert controlled.decide_controller(10, lambda *_: {1: guess}, rng) == {1: guess}

    def guess_attack(inputs, _move, target, _rng):
        assert 2 not in inputs.mask.target_ids
        assert target is None
        return guess

    policies = {UnitType.TANK: UnitPolicies(
        lambda *_: Goal.hold(), lambda *_: None, lambda *_: 2, guess_attack,
    )}
    controlled.assign_goals(10, lambda *_: {
        0: Instruction(Goal.hold(), parameters=(("target_hint", 2),)),
    }, rng)
    for session in (local, controlled):
        with pytest.raises(ValueError, match="available proposal"):
            session.decide_unit_action(0, policies, rng)
        assert session.tick == 0

    # A trusted action script still resolves the joint attack after movement.
    result = local.step({0: guess, 2: Action.move(Direction.W)})
    assert result.event.outcomes[0] is InteractionStatus.HIT
    assert result.state.get_unit(2).health == 80


def test_direct_actions_cannot_bypass_movement_mask(initial):
    game = new_session(initial, controllers=(Controller(10, 0),), assignments={0: 10})
    rng = default_rng(30)
    blocked = Action.move(Direction.N)
    with pytest.raises(ValueError, match="tick-start mask"):
        game.decide_unit(0, lambda *_: blocked, rng)
    with pytest.raises(ValueError, match="tick-start mask"):
        game.decide_controller(10, lambda *_: {0: blocked}, rng)


@pytest.mark.parametrize("terminal_at_reset", [False, True])
def test_terminal_session_blocks_all_policy_callbacks_and_updates(initial, terminal_at_reset):
    if terminal_at_reset:
        initial = replace(initial, units=tuple(
            replace(unit, lifecycle=Lifecycle.DESTROYED, health=0) if unit.team_id == 1 else unit
            for unit in initial.units
        ))
    game = GameSession(
        initial, seed=7, time_step=1.0, max_steps=1, controllers=(Controller(10, 0),),
        assignments={0: 10},
    )
    if not terminal_at_reset:
        game.set_instruction(10, 0, Instruction(Goal.goto(2, 1)))
        game.step()
    assert game.outcome is not None
    prior_report = game.report_for_unit(0)
    assert game.action_mask(0).kinds == (False, False, False)
    rng = default_rng(30)
    rng_before = deepcopy(rng.bit_generator.state)
    calls = []

    def callback(*_):
        calls.append(True)
        rng.random()
        return Action.idle()

    policies = {UnitType.TANK: UnitPolicies(callback, callback, callback, callback)}
    for request in (
        lambda: game.decide_unit(0, callback, rng),
        lambda: game.decide_unit_action(0, policies, rng),
        lambda: game.decide_controller(10, callback, rng),
        lambda: game.assign_goals(10, callback, rng),
        lambda: game.set_instruction(10, 0, Instruction(Goal.hold())),
    ):
        with pytest.raises(ValueError, match="running episode"):
            request()
    assert not calls
    assert rng.bit_generator.state == rng_before
    assert game.report_for_unit(0) == prior_report
