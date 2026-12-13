import json
import re
from base64 import b64decode
from dataclasses import replace

import pytest
from numpy.random import default_rng

from gmcs.actions import Action, Direction
from gmcs.communication import Controller, Instruction
from gmcs.engine import PivotStatus
from gmcs.game_state import GameState, TeamState
from gmcs.goals import Goal
from gmcs.reference_policies import (
    direct_destination_controller,
    random_legal_policies,
    rule_based_policies,
    stationary_policies,
)
from gmcs.replay import ReplayRecorder
from gmcs.scoring import EpisodeScoring
from gmcs.session import GameSession
from gmcs.state_io import state_to_dict
from gmcs.terrain import TerrainMap
from gmcs.units import Lifecycle, UnitSpec, UnitState, UnitType
from gmcs.visualization import render_replay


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


def _initial(terrain, *units):
    spec = UnitSpec(25, 10, 2, 1, 1.5, 360, 2, 1)
    return GameState(terrain, dict.fromkeys(UnitType, spec), (TeamState(4), TeamState(9)), units)


def _embedded(html):
    match = re.search(r'<script id="replay-data" type="application/json">(.*?)</script>', html)
    assert match
    return json.loads(match.group(1))


@pytest.mark.parametrize("centralized", [False, True])
def test_complete_baseline_episodes_are_identical_with_and_without_rendering(terrain, centralized):
    initial = _initial(
        terrain,
        UnitState(0, 4, UnitType.TANK, (1, 1), 90, 25),
        UnitState(1, 4, UnitType.SHIP, (0, 3), 90, 25),
        UnitState(2, 4, UnitType.DRONE, (2, 2), 90, 25),
        UnitState(3, 9, UnitType.TANK, (6, 6), 270, 25),
        UnitState(4, 9, UnitType.SHIP, (7, 4), 270, 25),
        UnitState(5, 9, UnitType.DRONE, (5, 5), 270, 25),
    )
    random = random_legal_policies()
    stationary = stationary_policies()
    policies = {
        4: {UnitType.TANK: rule_based_policies(), UnitType.SHIP: random, UnitType.DRONE: random},
        9: dict.fromkeys(UnitType, stationary),
    }

    def run(render):
        controls = (Controller(10, 4), Controller(11, 9)) if centralized else ()
        controller_ids = {controller.team_id: controller.controller_id for controller in controls}
        session = GameSession(
            initial, seed=123, time_step=0.5, max_steps=12, controllers=controls,
            assignments={unit.unit_id: controller_ids[unit.team_id] for unit in initial.units}
            if controls else {},
        )
        policy_rng = default_rng(59)
        recorder = ReplayRecorder(initial, observers=(0,)) if render else None
        state = initial
        states = []
        while True:
            if session.outcome is None:
                for controller in controls:
                    session.assign_goals(
                        controller.controller_id, direct_destination_controller, policy_rng,
                    )
            if recorder:
                recorder.capture(
                    state, tick=session.tick, outcome=session.outcome,
                    reports=(session.report_for_unit(unit.unit_id) for unit in state.units),
                )
                html = render_replay(recorder.to_json())
                assert _embedded(html)["frames"][-1]["tick"] == session.tick
            states.append(state_to_dict(state))
            if session.outcome is not None:
                break
            actions = {
                unit.unit_id: session.decide_unit_action(
                    unit.unit_id, policies[unit.team_id], policy_rng,
                )
                for unit in state.units if unit.lifecycle is Lifecycle.ACTIVE
            }
            state = session.step(actions).state

        assert session.tick > 0
        assert any(event.actions[1] != Action.idle() for event in session.history)
        if recorder:
            recording = _embedded(html)
            assert len(recording["frames"]) == session.tick + 1
            assert recording["frames"][-1]["outcome"]["reason"] == session.outcome.reason.value
            assert bool(recording["frames"][0]["goals"]) is centralized
            expected = EpisodeScoring.from_initial_state(initial).scores(state)
            assert recording["frames"][-1]["scores"] == {
                str(team_id): score for team_id, score in expected.items()
            }
        return states, session.history, session.outcome, policy_rng.bit_generator.state

    assert run(render=True) == run(render=False)


def test_replay_preserves_goals_and_historical_observations(terrain):
    initial = _initial(
        terrain,
        UnitState(0, 4, UnitType.TANK, (1, 1), 90, 25),
        UnitState(2**60 + 1, 9, UnitType.DRONE, (1, 2), 90, 25),
    )
    enemy = initial.units[1].unit_id
    session = GameSession(
        initial, seed=7, time_step=1.0, max_steps=1,
        controllers=(Controller(0, 4),), assignments={0: 0},
    )
    session.set_instruction(0, 0, Instruction(Goal.goto(4, 2)))
    recorder = ReplayRecorder(initial, observers=(0,))
    recorder.capture(initial, tick=0, reports=(session.report_for_unit(0),))
    result = session.step({enemy: Action.move(Direction.E)})
    recorder.capture(
        result.state, tick=1, outcome=result.event.outcome, reports=(session.report_for_unit(0),),
    )

    recording = json.loads(recorder.to_json())
    assert _embedded(render_replay(recorder.to_json())) == recording
    assert recording["size"] == 8
    assert recording["terrain"] == terrain.cells.ravel().tolist()
    first, last = recording["frames"]
    assert [unit["id"] for unit in first["units"]] == ["0", str(enemy)]
    assert first["units"][0]["health"] == 25
    assert first["goals"] == {"0": {"kind": "goto", "destination": [2, 4]}}
    assert first["observers"]["0"]["current"] == [str(enemy)]
    assert b64decode(first["observers"]["0"]["vision"])[1 * 8 + 2] == 1
    assert last["observers"]["0"]["current"] == []
    assert last["observers"]["0"]["memory"] == [
        {"id": str(enemy), "team": "9", "cell": [1, 2], "tick": 0},
    ]
    assert last["units"][1]["cell"] == [1, 3]
    assert last["outcome"] == {"reason": "time_limit", "winner": None}
    last["observers"] = {}
    with pytest.raises(ValueError, match="same observers"):
        render_replay(json.dumps(recording))


def test_replay_rejects_missing_frames_observers_and_unsupported_version(terrain):
    initial = _initial(terrain, UnitState(0, 4, UnitType.TANK, (1, 1), 90, 25))
    recorder = ReplayRecorder(initial, observers=(0,))
    with pytest.raises(ValueError, match="at least one frame"):
        recorder.to_json()
    with pytest.raises(ValueError, match="consecutive ticks"):
        recorder.capture(initial, tick=1)
    with pytest.raises(ValueError, match="each selected observer"):
        recorder.capture(initial, tick=0)
    with pytest.raises(ValueError, match="Unsupported replay version"):
        render_replay('{"version":3,"frames":[{}]}')


def test_revision_ten_replay_records_only_selected_observer_sector_and_pivots(terrain):
    initial = _initial(
        terrain,
        UnitState(0, 4, UnitType.TANK, (1, 1), 90, 25),
        UnitState(1, 9, UnitType.TANK, (1, 2), 270, 25),
    )
    session = GameSession(initial, seed=7, time_step=1.0, max_steps=2, rules_revision=10)
    recorder = ReplayRecorder(initial, observers=(0,), rules_revision=10)
    reports = (
        replace(session.report_for_unit(0), incoming_fire_direction=Direction.E),
        replace(session.report_for_unit(1), incoming_fire_direction=Direction.W),
    )
    recorder.capture(initial, tick=0, reports=reports, pivoted_unit_ids=(1,))
    data = _embedded(render_replay(recorder.to_json()))
    assert data["version"] == 2
    frame = data["frames"][0]
    assert frame["units"][0]["orientation"] == 90
    assert frame["pivoted"] == ["1"]
    assert frame["observers"]["0"]["incoming_fire_direction"] == "e"
    assert "1" not in frame["observers"]

    for section, key, value in (
        (frame["units"][0], "orientation", 360),
        (frame["observers"]["0"], "incoming_fire_direction", "secret"),
        (frame, "pivoted", ["1", "1"]),
    ):
        original = section[key]
        section[key] = value
        with pytest.raises(ValueError):
            render_replay(json.dumps(data))
        section[key] = original


def test_revision_ten_replay_captures_pivot_outcome(terrain):
    initial = _initial(
        terrain,
        UnitState(0, 4, UnitType.TANK, (1, 1), 90, 25),
        UnitState(1, 9, UnitType.TANK, (6, 6), 270, 25),
    )
    session = GameSession(initial, seed=7, time_step=1.0, max_steps=2, rules_revision=10)
    recorder = ReplayRecorder(initial, observers=(0,), rules_revision=10)
    recorder.capture(initial, tick=0, reports=(session.report_for_unit(0),))
    result = session.step({0: Action.pivot(Direction.N)})
    pivots = (unit_id for unit_id, outcome in result.event.outcomes.items()
              if outcome is PivotStatus.PIVOTED)
    recorder.capture(result.state, tick=1, reports=(session.report_for_unit(0),),
                     pivoted_unit_ids=pivots)
    frame = _embedded(render_replay(recorder.to_json()))["frames"][1]
    assert frame["pivoted"] == ["0"]
    assert frame["units"][0]["orientation"] == 0
    assert frame["units"][0]["cell"] == [1, 1]


@pytest.mark.parametrize(
    ("section", "key", "invalid_value", "error"),
    [
        ("root", "size", True, "grid size"),
        ("root", "terrain", [], "terrain"),
        ("root", "teams", ["4", "4"], "team IDs"),
        ("root", "frames", [{}], "frame 0 requires fields"),
        ("frame", "units", [{}], "frame 0 unit requires fields"),
        ("frame", "scores", {"4": 0.0}, "finite score"),
        ("frame", "tick", 1, "consecutive"),
        ("frame", "goals", {"0": {"kind": "goto", "destination": [9, 0]}}, "invalid goal"),
        ("frame", "outcome", {"reason": "time_limit"}, "outcome requires fields"),
        ("frame", "observers", {"0": {"vision": "?", "current": [], "memory": []}}, "base64"),
    ],
)
def test_replay_rejects_malformed_version_one_recordings(
    terrain, section, key, invalid_value, error,
):
    initial = _initial(terrain, UnitState(0, 4, UnitType.TANK, (1, 1), 90, 25))
    recorder = ReplayRecorder(initial)
    recorder.capture(initial, tick=0)
    data = json.loads(recorder.to_json())
    target = data if section == "root" else data["frames"][0]
    target[key] = invalid_value
    with pytest.raises(ValueError, match=error):
        render_replay(json.dumps(data))
