from dataclasses import replace
from math import fsum

import pytest

from gmcs.engine import Action, EndReason, GameEngine
from gmcs.evaluation import collect_metrics
from gmcs.game_state import GameState, TeamState
from gmcs.movement import Direction
from gmcs.rewards import ScoreDeltaReward
from gmcs.scoring import EpisodeScoring, surviving_values
from gmcs.terrain import TerrainMap
from gmcs.units import Lifecycle, UnitSpec, UnitState, UnitType


@pytest.fixture
def initial():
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
    tank = UnitSpec(20, 10, 1, 1, 8, 360, 2, 6)
    return GameState(
        terrain,
        {UnitType.TANK: tank, UnitType.DRONE: replace(tank, point_value=8), UnitType.SHIP: tank},
        (TeamState(9), TeamState(4)),
        (
            UnitState(11, 9, UnitType.TANK, (5, 5), 270, 20),
            UnitState(10, 4, UnitType.DRONE, (1, 1), 90, 20),
            UnitState(12, 9, UnitType.TANK, (1, 2), 270, 20),
        ),
    )


def test_point_outcome_score_reward_and_metrics_at_time_limit(initial):
    engine = GameEngine(initial, seed=7, time_step=1, max_steps=3)
    scoring = EpisodeScoring.from_initial_state(initial)
    reward = ScoreDeltaReward(scoring)
    previous = engine.state
    assert scoring.initial_total == 20
    assert scoring.scores(previous) == {4: -0.2, 9: 0.2}
    action_batches = [
        {10: Action.attack(12), 11: Action.move(Direction.W)},
        {10: Action.attack(12)},
        {11: Action.attack(999)},
    ]
    rewards = []
    for actions in action_batches:
        result = engine.step(actions)
        rewards.append(reward(previous, result.event.actions, result.state))
        previous = result.state
        if result.event.tick == 1:
            assert result.state.get_unit(12).health == 10
            assert surviving_values(result.state) == {4: 8, 9: 12}
        if result.event.tick == 2:
            assert result.event.outcome is None

    outcome = result.event.outcome
    assert outcome == engine.outcome
    assert outcome.reason is EndReason.TIME_LIMIT
    assert not outcome.is_draw
    assert outcome.winning_team_id == 4
    assert surviving_values(result.state) == {4: 8, 9: 6}
    assert scoring.scores(result.state) == {4: 0.1, 9: -0.1}
    assert rewards[0] == rewards[2] == {4: 0.0, 9: 0.0}
    assert rewards[1] == pytest.approx({4: 0.3, 9: -0.3})
    for step_reward in rewards:
        assert step_reward[4] == -step_reward[9]
    for team_id, score in scoring.scores(result.state).items():
        assert fsum(step[team_id] for step in rewards) == pytest.approx(
            score - scoring.scores(initial)[team_id],
        )

    metrics = collect_metrics(initial, result.state, engine.history)
    assert (metrics.ticks, metrics.elapsed_time) == (3, 3.0)
    drone, mover, casualty = metrics.units
    assert (drone.unit_id, drone.attacks_hit, drone.moves_succeeded) == (10, 2, 0)
    assert (mover.unit_id, mover.attacks_hit, mover.moves_succeeded) == (11, 0, 1)
    assert casualty.unit_id == 12
    assert casualty.active_at_start and not casualty.active_at_end
    assert (casualty.initial_health, casualty.final_health) == (20, 0)
    team_a, team_b = metrics.teams
    assert (team_a.team_id, team_a.attacks_hit, team_a.surviving_value) == (4, 2, 8)
    assert (team_b.team_id, team_b.moves_succeeded, team_b.attacks_hit) == (9, 1, 0)
    assert (team_b.initial_units, team_b.surviving_units) == (2, 1)
    assert (team_b.initial_value, team_b.surviving_value) == (12, 6)
    assert (team_a.damage_dealt, team_a.damage_received) == (20, 0)
    assert (team_b.damage_dealt, team_b.damage_received) == (0, 20)
    assert (team_a.active_unit_ticks, team_a.idle_unit_ticks) == (3, 1)
    assert (team_b.active_unit_ticks, team_b.idle_unit_ticks) == (5, 3)
    assert (team_a.first_enemy_contact_tick, team_a.first_enemy_contact_time) == (0, 0.0)

    # A runner can choose another transition reward with the same replay.
    def constant_reward(previous, action, successor):
        return {4: 42, 9: 42}

    recorded = engine.history
    previous = engine.reset()
    for event in recorded:
        replayed = engine.step(event.actions)
        assert constant_reward(previous, event.actions, replayed.state) == {4: 42, 9: 42}
        previous = replayed.state
    assert engine.history == recorded
    assert collect_metrics(initial, previous, engine.history) == metrics


def test_metrics_bind_prefix_and_reject_mixed_or_misaligned_boundaries(initial):
    engine = GameEngine(initial, seed=7, time_step=1, max_steps=4)
    first = engine.step({10: Action.attack(12)})
    second = engine.step()
    assert collect_metrics(initial, first.state, (first.event,)).ticks == 1
    with pytest.raises(ValueError, match="final snapshot"):
        collect_metrics(initial, first.state, ())
    with pytest.raises(ValueError, match="final snapshot"):
        collect_metrics(initial, second.state, (first.event,))

    independent = GameEngine(initial, seed=7, time_step=1, max_steps=4)
    independent_initial = independent.state
    independent.step({10: Action.attack(12)})
    independent_second = independent.step()
    with pytest.raises(ValueError, match="one episode"):
        collect_metrics(initial, independent_second.state, (first.event, independent_second.event))
    with pytest.raises(ValueError, match="final snapshot"):
        collect_metrics(initial, independent_second.state, engine.history)
    with pytest.raises(ValueError, match="one episode"):
        collect_metrics(independent_initial, first.state, (first.event,))

    # Idle states can have identical gameplay fields at different ticks.
    engine.reset()
    idle = engine.step()
    assert sorted(idle.state.units, key=lambda unit: unit.unit_id) == (
        sorted(initial.units, key=lambda unit: unit.unit_id)
    )
    with pytest.raises(ValueError, match="final snapshot"):
        collect_metrics(initial, idle.state, ())


def test_first_enemy_contact_can_occur_after_the_initial_snapshot(initial):
    specs = {kind: replace(spec, vision_range=1) for kind, spec in initial.specs.items()}
    state = replace(initial, specs=specs, units=(
        initial.units[1], replace(initial.units[2], position=(1, 3)),
    ))
    engine = GameEngine(state, seed=7, time_step=0.5, max_steps=2)
    assert all(
        team.first_enemy_contact_tick is None
        for team in collect_metrics(state, engine.state, engine.history).teams
    )
    first = engine.step({12: Action.move(Direction.W)})
    assert [
        (team.first_enemy_contact_tick, team.first_enemy_contact_time)
        for team in collect_metrics(state, first.state, engine.history).teams
    ] == [(1, 0.5), (1, 0.5)]


@pytest.mark.parametrize("difference", [0, 1])
def test_time_limit_compares_exact_values_even_when_counts_match(initial, difference):
    huge = 10**30
    specs = {kind: replace(spec, point_value=huge) for kind, spec in initial.specs.items()}
    specs[UnitType.TANK] = replace(specs[UnitType.TANK], point_value=huge + difference)
    state = replace(initial, specs=specs, units=initial.units[:2])
    engine = GameEngine(state, seed=7, time_step=1, max_steps=1)
    outcome = engine.step().event.outcome
    assert outcome.reason is EndReason.TIME_LIMIT
    assert outcome.is_draw == (difference == 0)
    assert outcome.winning_team_id == (9 if difference else None)


def test_undiscounted_rewards_telescope_across_multiple_score_changes(initial):
    state = replace(
        initial,
        specs={kind: replace(spec, damage=20) for kind, spec in initial.specs.items()},
        units=(replace(initial.units[0], position=(2, 1)), *initial.units[1:]),
    )
    engine = GameEngine(state, seed=7, time_step=1, max_steps=5)
    scoring = EpisodeScoring.from_initial_state(state)
    reward = ScoreDeltaReward(scoring)

    previous = engine.state
    rewards = []
    for target in (12, 11):
        result = engine.step({10: Action.attack(target)})
        rewards.append(reward(previous, result.event.actions, result.state))
        previous = result.state

    assert engine.outcome.reason is EndReason.ELIMINATION
    assert engine.outcome.winning_team_id == 4
    assert [step[4] for step in rewards] == pytest.approx([0.3, 0.3])
    assert scoring.scores(previous) == {4: 0.4, 9: -0.4}
    for team_id, score in scoring.scores(previous).items():
        assert fsum(step[team_id] for step in rewards) == pytest.approx(
            score - scoring.scores(state)[team_id],
        )


def test_elimination_with_zero_value_survivors_is_a_draw(initial):
    specs = {kind: replace(spec, point_value=0) for kind, spec in initial.specs.items()}
    state = replace(initial, specs=specs, units=initial.units[1:])
    engine = GameEngine(state, seed=7, time_step=1, max_steps=2)
    scoring = EpisodeScoring.from_initial_state(state)
    initial_scores = {4: 0.0, 9: 0.0}
    assert scoring.scores(state) == initial_scores
    first = engine.step({10: Action.attack(12)})
    result = engine.step({10: Action.attack(12)})
    assert result.event.outcome.reason is EndReason.ELIMINATION
    assert result.event.outcome.is_draw
    assert result.event.outcome.winning_team_id is None
    assert scoring.scores(result.state) == initial_scores
    assert ScoreDeltaReward(scoring)(first.state, result.event.actions, result.state) == (
        initial_scores
    )


def test_tick_zero_terminal_metrics_and_normalization_ignore_already_destroyed_units(initial):
    state = replace(
        initial,
        units=tuple(
            replace(unit, lifecycle=Lifecycle.DESTROYED, health=0) if unit.team_id == 9 else unit
            for unit in initial.units
        ),
    )
    engine = GameEngine(state, seed=7, time_step=1, max_steps=1)
    scoring = EpisodeScoring.from_initial_state(state)
    assert scoring.initial_total == 8
    assert scoring.scores(engine.state) == {4: 1.0, 9: -1.0}
    assert engine.outcome.winning_team_id == 4
    metrics = collect_metrics(state, engine.state, engine.history)
    assert (metrics.ticks, metrics.elapsed_time) == (0, 0.0)
    assert (metrics.teams[1].initial_units, metrics.teams[1].surviving_units) == (0, 0)
    assert (metrics.teams[1].initial_value, metrics.teams[1].surviving_value) == (0, 0)
