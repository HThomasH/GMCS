from dataclasses import replace

import pytest
from numpy.random import PCG64, Generator, default_rng

from gmcs.engine import Action, ActionKind, EndReason, GameEngine, IdleStatus
from gmcs.game_state import GameState, TeamState, can_occupy
from gmcs.interactions import InteractionStatus
from gmcs.movement import Direction, MoveStatus
from gmcs.state_io import state_to_dict
from gmcs.terrain import TerrainMap
from gmcs.units import Lifecycle, UnitSpec, UnitState, UnitType


@pytest.fixture
def scenario():
    terrain = TerrainMap.from_ascii("""\
~~~~~~~~
~......~
~......~
~..^^..~
~..^^..~
~......~
~......~
~~~~~~~~
""")
    base_spec = UnitSpec(20, 20, 2, 1, 8, 360, 2, 1)

    def build(*units, **overrides):
        spec = replace(base_spec, **overrides)
        return GameState(
            terrain, dict.fromkeys(UnitType, spec), (TeamState(0), TeamState(1)), units,
        )

    return build


def unit(unit_id, cell, kind=UnitType.TANK, **changes):
    return replace(UnitState(unit_id, unit_id % 2, kind, cell, 90, 20), **changes)


def test_movement_precedes_attacks_on_the_moved_positions(scenario):
    state = scenario(unit(0, (1, 1)), unit(1, (1, 2)), damage=5)
    engine = GameEngine(state, seed=4, time_step=0.5, max_steps=3)

    left = engine.step({0: Action.attack(1), 1: Action.move(Direction.E)})
    assert left.state.get_unit(1).position == (1, 3)
    assert left.event.outcomes == {0: InteractionStatus.OUT_OF_RANGE, 1: MoveStatus.MOVED}
    assert left.state.get_unit(1).health == 20

    returned = engine.step({0: Action.attack(1), 1: Action.move(Direction.W)})
    assert returned.state.get_unit(1).position == (1, 2)
    assert returned.state.get_unit(1).orientation == 270
    assert returned.event.outcomes == {0: InteractionStatus.HIT, 1: MoveStatus.MOVED}
    assert returned.state.get_unit(1).health == 15
    assert returned.event.tick == engine.tick == 2
    assert returned.event.elapsed_time == engine.elapsed_time == 1
    assert engine.history == (left.event, returned.event)


@pytest.mark.parametrize(
    ("retaliates", "reason", "winner", "destroyed"),
    [
        (False, EndReason.ELIMINATION, 0, (1,)),
        (True, EndReason.DRAW, None, (0, 1)),
    ],
)
def test_elimination_and_mutual_destruction_take_precedence_at_limit(
    scenario, retaliates, reason, winner, destroyed,
):
    state = scenario(unit(1, (1, 2)), unit(0, (1, 1)))
    engine = GameEngine(state, seed=4, time_step=0.25, max_steps=1)
    actions = {0: Action.attack(1)}
    if retaliates:
        actions[1] = Action.attack(0)
    result = engine.step(actions)
    assert result.event.outcomes[0] is InteractionStatus.HIT
    assert result.event.outcomes[1] is (
        InteractionStatus.HIT if retaliates else IdleStatus.IDLED
    )
    assert result.event.destroyed_unit_ids == destroyed
    assert result.event.outcome == engine.outcome
    assert engine.outcome.reason is reason
    assert engine.outcome.winning_team_id == winner
    for unit_id in destroyed:
        dead = result.state.get_unit(unit_id)
        assert dead.lifecycle is Lifecycle.DESTROYED
        assert dead.health == 0
        assert result.state.occupant_at(dead.position) is None

    with pytest.raises(RuntimeError):
        engine.step()
    assert engine.history == (result.event,)
    assert engine.tick == 1
    assert engine.elapsed_time == 0.25
    assert engine.reset() == state
    assert engine.history == ()
    assert engine.tick == 0
    assert engine.elapsed_time == 0
    assert engine.outcome is None


@pytest.mark.parametrize("health", [1.0, 1.000000000000001])
def test_decimal_damage_eliminates_at_exact_total_and_preserves_a_positive_remainder(
    scenario, health,
):
    state = scenario(
        unit(0, (1, 1), health=health), unit(1, (1, 2), health=health),
        health=health, damage=0.1, attack_frequency=1,
    )
    engine = GameEngine(state, seed=4, time_step=1.0, max_steps=10)
    for tick in range(1, 11):
        result = engine.step({0: Action.attack(1)})
        assert result.event.tick == tick
        assert result.event.outcomes[0] is InteractionStatus.HIT
        if tick < 10:
            assert result.event.outcome is None
            assert result.state.get_unit(1).lifecycle is Lifecycle.ACTIVE

    target = result.state.get_unit(1)
    if health == 1.0:
        assert target.health == 0
        assert target.lifecycle is Lifecycle.DESTROYED
        assert result.event.destroyed_unit_ids == (1,)
        assert result.event.outcome.reason is EndReason.ELIMINATION
        assert result.event.outcome.winning_team_id == 0
    else:
        assert 0 < target.health < 2e-15
        assert target.lifecycle is Lifecycle.ACTIVE
        assert result.event.destroyed_unit_ids == ()
        assert result.event.outcome.reason is EndReason.TIME_LIMIT


@pytest.mark.parametrize("survivor", [False, True])
def test_initial_terminal_state_blocks_steps_and_persists_on_reset(scenario, survivor):
    alive = unit(1, (1, 2))
    dead = unit(0, (1, 1), health=0, lifecycle=Lifecycle.DESTROYED)
    state = scenario(dead, alive) if survivor else scenario(dead)
    engine = GameEngine(state, seed=4, time_step=0.25, max_steps=1)
    assert engine.outcome.reason is (EndReason.ELIMINATION if survivor else EndReason.DRAW)
    assert engine.outcome.winning_team_id == (1 if survivor else None)
    terminal = engine.outcome
    with pytest.raises(RuntimeError):
        engine.step()
    assert engine.reset() == state
    assert engine.outcome == terminal
    assert engine.tick == 0
    assert engine.history == ()


@pytest.mark.parametrize(
    "overrides",
    [
        {"seed": True},
        {"seed": 2**64},
        {"time_step": 0.0},
        {"time_step": float("nan")},
        {"max_steps": 0},
        {"max_steps": 1.0},
        {"time_step": 1e308, "max_steps": 2},
    ],
)
def test_episode_settings_must_produce_a_valid_seed_and_duration(scenario, overrides):
    settings = {"seed": 4, "time_step": 0.25, "max_steps": 1}
    settings.update(overrides)
    state = scenario(unit(0, (1, 1)), unit(1, (1, 2)))
    with pytest.raises(ValueError):
        GameEngine(state, **settings)


def test_idle_and_rejected_actions_advance_both_cooldowns_once(scenario):
    state = scenario(
        unit(0, (1, 1), attack_cooldown=0.25, movement_cooldown=0.5),
        unit(1, (1, 2), attack_cooldown=0.5, movement_cooldown=0.5),
        damage=5,
    )
    engine = GameEngine(state, seed=4, time_step=0.25, max_steps=4)
    first = engine.step({0: Action.attack(1)})
    assert first.event.actions == {0: Action.attack(1), 1: Action.idle()}
    assert first.event.outcomes == {0: InteractionStatus.COOLDOWN, 1: IdleStatus.IDLED}
    assert first.state.get_unit(1).health == 20
    assert first.state.get_unit(0).attack_cooldown == 0
    assert first.state.get_unit(0).movement_cooldown == 0.25
    assert first.state.get_unit(1).attack_cooldown == 0.25
    assert first.state.get_unit(1).movement_cooldown == 0.25

    second = engine.step({0: Action.attack(1), 1: Action.move(Direction.E)})
    assert second.event.outcomes == {0: InteractionStatus.HIT, 1: MoveStatus.COOLDOWN}
    assert second.state.get_unit(1).health == 15
    assert second.state.get_unit(0).attack_cooldown == 0.25
    assert second.state.get_unit(0).movement_cooldown == 0
    assert second.state.get_unit(1).attack_cooldown == 0
    assert second.state.get_unit(1).movement_cooldown == 0


def test_gameplay_rejections_return_statuses_and_destroyed_units_are_not_idled(scenario):
    state = scenario(
        unit(0, (1, 1)), unit(1, (1, 2)),
        unit(2, (1, 3), health=0, lifecycle=Lifecycle.DESTROYED),
    )
    engine = GameEngine(state, seed=4, time_step=0.25, max_steps=4)
    rejected = engine.step({0: Action.move(Direction.N), 1: Action.attack(88)})
    assert rejected.event.outcomes == {
        0: MoveStatus.IMPASSABLE, 1: InteractionStatus.UNKNOWN_TARGET,
    }
    assert rejected.event.destroyed_unit_ids == ()
    assert rejected.state == state
    assert engine.step({2: Action.idle()}).event.outcomes == {
        0: IdleStatus.IDLED, 1: IdleStatus.IDLED, 2: IdleStatus.INACTIVE,
    }


@pytest.mark.parametrize(
    "make_actions",
    [
        lambda: {99: Action.idle()},
        lambda: {False: Action.idle()},
        lambda: {0: "idle"},
        lambda: [(0, Action.idle()), (0, Action.move(Direction.E))],
        lambda: {0: Action(ActionKind.MOVE)},
        lambda: {0: Action(ActionKind.ATTACK, direction=Direction.E, target_id=1)},
        lambda: {0: Action.attack(True)},
    ],
)
def test_malformed_joint_actions_leave_tick_and_random_stream_unchanged(scenario, make_actions):
    state = scenario(unit(0, (1, 1)), unit(1, (1, 3)))
    engine = GameEngine(state, seed=5, time_step=0.5, max_steps=4)
    with pytest.raises((TypeError, ValueError)):
        engine.step(make_actions())
    assert engine.state == state
    assert engine.history == ()
    assert engine.tick == 0
    assert engine.elapsed_time == 0
    assert engine.outcome is None

    valid = {0: Action.move(Direction.E), 1: Action.move(Direction.W)}
    baseline = GameEngine(state, seed=5, time_step=0.5, max_steps=4)
    result = engine.step(valid)
    expected = baseline.step(valid)
    assert result.event == expected.event
    assert result.state == expected.state


def test_initial_state_actions_and_published_snapshots_are_isolated(scenario):
    initial = scenario(unit(0, (1, 1)), unit(1, (1, 3)))
    original = state_to_dict(initial)
    engine = GameEngine(initial, seed=4, time_step=0.5, max_steps=3)
    initial.get_unit(0).health = 1
    engine.state.get_unit(1).health = 1
    assert state_to_dict(engine.state) == original

    submitted = {0: Action.move(Direction.E)}
    result = engine.step(submitted)
    submitted[0] = Action.idle()
    result.state.get_unit(0).position = (6, 6)
    assert engine.state.get_unit(0).position == (1, 2)
    assert engine.history[0].actions[0] == Action.move(Direction.E)
    with pytest.raises(TypeError):
        result.event.actions[0] = Action.idle()
    with pytest.raises(TypeError):
        result.event.outcomes[0] = IdleStatus.IDLED

    reset_state = engine.reset()
    reset_state.get_unit(0).health = 1
    assert state_to_dict(engine.state) == original


def test_seeded_contests_are_canonical_and_replay_after_reset(scenario):
    initial = scenario(unit(0, (1, 1)), unit(1, (1, 3)))
    shuffled = replace(initial, units=initial.units[::-1])
    seed = 12
    engine = GameEngine(initial, seed=seed, time_step=0.5, max_steps=16)
    reordered = GameEngine(shuffled, seed=seed, time_step=0.5, max_steps=16)

    def run(engine, reverse_actions=False):
        oracle = Generator(PCG64(seed))
        trace = []
        proposals = [(0, Action.move(Direction.E)), (1, Action.move(Direction.W))]
        for _ in range(8):
            winner = int(oracle.integers(2))
            actions = dict(reversed(proposals) if reverse_actions else proposals)
            contest = engine.step(actions)
            assert contest.event.outcomes[winner] is MoveStatus.MOVED
            assert contest.event.outcomes[1 - winner] is MoveStatus.CONTEST_LOST
            assert contest.state.get_unit(winner).position == (1, 2)
            backtrack = Direction.W if winner == 0 else Direction.E
            restored = engine.step({winner: Action.move(backtrack)})
            assert restored.state.get_unit(0).position == (1, 1)
            assert restored.state.get_unit(1).position == (1, 3)
            trace.extend((contest.event, restored.event))
        return tuple(trace)

    trace = run(engine)
    assert run(reordered, reverse_actions=True) == trace
    assert engine.history == trace
    assert engine.outcome.reason is EndReason.TIME_LIMIT
    assert engine.outcome.winning_team_id is None
    engine.reset()
    assert run(engine) == trace


def test_long_episode_preserves_state_invariants_and_truncates_at_exact_tick(scenario):
    initial = scenario(
        unit(0, (1, 1)), unit(1, (6, 6)),
        unit(2, (2, 2), UnitType.DRONE), unit(3, (5, 5), UnitType.DRONE),
        unit(4, (0, 1), UnitType.SHIP), unit(5, (7, 6), UnitType.SHIP),
        damage=0,
    )
    limit = 512
    time_step = 0.1
    engine = GameEngine(initial, seed=79, time_step=time_step, max_steps=limit)
    proposals = tuple(Action.move(direction) for direction in Direction) + (Action.idle(),)
    action_rng = default_rng(681)
    previous = initial
    for tick in range(1, limit + 1):
        actions = {
            unit.unit_id: proposals[action_rng.integers(len(proposals))]
            for unit in initial.units
        }
        result = engine.step(actions)
        result.state.validate()
        assert len({unit.position for unit in result.state.units}) == len(initial.units)
        for current in result.state.units:
            assert can_occupy(result.state.terrain, current.unit_type, current.position)
            assert result.state.occupant_at(current.position) == current
            assert current.health == 20
            assert current.lifecycle is Lifecycle.ACTIVE
            prior = previous.get_unit(current.unit_id)
            displacement = zip(prior.position, current.position, strict=True)
            assert max(abs(a - b) for a, b in displacement) <= 1
        assert result.event.tick == tick
        assert result.event.elapsed_time == tick * time_step
        assert (result.event.outcome is None) == (tick < limit)
        previous = result.state

    assert engine.tick == len(engine.history) == limit
    assert engine.elapsed_time == limit * time_step
    assert engine.outcome.reason is EndReason.TIME_LIMIT
    assert engine.outcome.winning_team_id is None
    with pytest.raises(RuntimeError):
        engine.step()
