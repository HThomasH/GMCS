"""Run and verify a complete GMCS match with the built-in rule-based agents."""

import argparse
import json
import webbrowser
from collections import Counter
from pathlib import Path

from numpy.random import default_rng

from gmcs.communication import Controller
from gmcs.config import load_unit_setup
from gmcs.engine import GameEngine, StepResult
from gmcs.game_state import GameState, can_occupy
from gmcs.initialization import initialize_game
from gmcs.interactions import InteractionStatus
from gmcs.movement import MoveStatus, plan_move
from gmcs.outcomes import EndReason
from gmcs.perception import has_line_of_sight, visible_unit_ids
from gmcs.reference_policies import direct_destination_controller, rule_based_policies
from gmcs.replay import ReplayRecorder
from gmcs.scoring import EpisodeScoring
from gmcs.session import GameSession
from gmcs.terrain import TerrainMap
from gmcs.units import Lifecycle, UnitType
from gmcs.visualization import render_replay

ROOT = Path(__file__).resolve().parents[1]
ENGINE_SEED = 57
POLICY_SEED = 11
TIME_STEP = 0.5
MAX_STEPS = 70


def build_scenario() -> GameState:
    terrain = TerrainMap.from_ascii("""\
~~~~~~~~
~~....~~
~~....~~
~~.^^.~~
~~.^^.~~
~~....~~
~~....~~
~~~~~~~~
""")
    specs, _ = load_unit_setup(ROOT / "configs" / "units.yaml")
    return initialize_game(
        terrain,
        specs,
        dict.fromkeys(UnitType, 1),
        positions={UnitType.TANK: [(1, 2)], UnitType.SHIP: [(1, 1)], UnitType.DRONE: [(2, 2)]},
    )


def verify_step(before: GameState, result: StepResult) -> None:
    """Audit realized motion and damage against the actions and event log."""
    state, event = result.state, result.event
    state.validate()
    damage: Counter[int] = Counter()
    for unit_id, status in event.outcomes.items():
        if status is InteractionStatus.HIT:
            actor = before.get_unit(unit_id)
            target_id = event.actions[unit_id].target_id
            assert target_id is not None
            assert before.get_unit(target_id).team_id != actor.team_id
            damage[target_id] += before.specs[actor.unit_type].damage

    destroyed = []
    for prior in before.units:
        unit = state.get_unit(prior.unit_id)
        expected_position = prior.position
        if event.outcomes.get(prior.unit_id) is MoveStatus.MOVED:
            direction = event.actions[prior.unit_id].direction
            assert direction is not None
            expected_position = plan_move(prior.position, direction).destination
        assert unit.position == expected_position
        assert unit.health == max(0, prior.health - damage[prior.unit_id])
        if prior.health > 0 and unit.health == 0:
            destroyed.append(unit.unit_id)
    assert tuple(sorted(destroyed)) == event.destroyed_unit_ids


def remaining_points(state: GameState) -> dict[int, int]:
    return {
        team.team_id: sum(
            state.specs[unit.unit_type].point_value
            for unit in state.units_for_team(team.team_id) if unit.lifecycle is Lifecycle.ACTIVE
        )
        for team in state.teams
    }


def run_match() -> tuple[str, dict]:
    initial = build_scenario()
    assert not has_line_of_sight(initial.terrain, (3, 2), (3, 5), UnitType.TANK)
    assert not has_line_of_sight(initial.terrain, (3, 2), (3, 5), UnitType.SHIP)
    assert has_line_of_sight(initial.terrain, (3, 2), (3, 5), UnitType.DRONE)

    units = {unit.unit_id: unit for unit in initial.units}
    teams = {unit_id: unit.team_id for unit_id, unit in units.items()}
    controllers = tuple(Controller(team.team_id, team.team_id) for team in initial.teams)
    settings = dict(seed=ENGINE_SEED, time_step=TIME_STEP, max_steps=MAX_STEPS)
    session = GameSession(initial, **settings, controllers=controllers, assignments=teams)
    recorder = ReplayRecorder(initial, observers=units)
    rng = default_rng(POLICY_SEED)
    policies = dict.fromkeys(UnitType, rule_based_policies())
    scoring = EpisodeScoring.from_initial_state(initial)
    initial_total = sum(remaining_points(initial).values())
    replay_engine = GameEngine(initial, **settings)

    moves: Counter[UnitType] = Counter()
    hits: Counter[UnitType] = Counter()
    blocked_moves: Counter[str] = Counter()
    destructions = []
    state = initial
    while True:
        values = remaining_points(state)
        expected = (values[0] - values[1]) / initial_total
        assert scoring.scores(state) == {0: expected, 1: -expected}
        if session.outcome is None:
            for controller in controllers:
                session.assign_goals(controller.controller_id, direct_destination_controller, rng)
        reports = tuple(session.report_for_unit(unit_id) for unit_id in units)
        for report in reports:
            unit_id = report.own_unit.unit_id
            goal = report.goal
            if goal is not None and goal.destination is not None:
                assert can_occupy(state.terrain, units[unit_id].unit_type, goal.destination)
            assert tuple(item.contact.unit_id for item in report.contacts if item.current) == (
                visible_unit_ids(state, unit_id)
            )
        recorder.capture(state, tick=session.tick, outcome=session.outcome, reports=reports)
        if session.outcome is not None:
            break
        actions = {
            unit.unit_id: session.decide_unit_action(unit.unit_id, policies, rng)
            for unit in state.units if unit.lifecycle is Lifecycle.ACTIVE
        }
        result = session.step(actions)
        verify_step(state, result)
        assert replay_engine.step(actions) == result
        assert scoring.scores(result.state) == scoring.scores(state) or (
            result.event.destroyed_unit_ids
        )
        state = result.state
        for unit_id, status in result.event.outcomes.items():
            if status is MoveStatus.MOVED:
                moves[units[unit_id].unit_type] += 1
            elif isinstance(status, MoveStatus):
                blocked_moves[status.value] += 1
            elif status is InteractionStatus.HIT:
                hits[units[unit_id].unit_type] += 1
        for unit_id in result.event.destroyed_unit_ids:
            unit = units[unit_id]
            destructions.append({
                "tick": result.event.tick,
                "id": unit_id,
                "team": unit.team_id,
                "type": unit.unit_type.value,
            })

    outcome = session.outcome
    winner = outcome.winning_team_id
    assert set(moves) == set(hits) == set(UnitType)
    assert destructions
    assert winner == (None if values[0] == values[1] else max(values, key=values.__getitem__))
    if outcome.reason is EndReason.TIME_LIMIT:
        assert session.tick == MAX_STEPS
        assert all(values.values())
    else:
        assert not all(values.values())
    return recorder.to_json(), {
        "engine_seed": ENGINE_SEED,
        "policy_seed": POLICY_SEED,
        "time_step": TIME_STEP,
        "max_steps": MAX_STEPS,
        "ticks": session.tick,
        "outcome": outcome.reason.value,
        "winner": winner,
        "surviving_points": values,
        "scores": scoring.scores(state),
        "successful_moves": moves,
        "blocked_moves": blocked_moves,
        "hits": hits,
        "destructions": destructions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "rule-based-match")
    parser.add_argument("--open", action="store_true", help="Open the replay in a browser")
    arguments = parser.parse_args()
    recording, summary = run_match()
    arguments.output.mkdir(parents=True, exist_ok=True)
    (arguments.output / "replay.json").write_text(recording, encoding="utf-8")
    (arguments.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    viewer = arguments.output / "replay.html"
    viewer.write_text(render_replay(recording), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Replay: {viewer.resolve()}")
    if arguments.open:
        webbrowser.open(viewer.resolve().as_uri())


if __name__ == "__main__":
    main()
