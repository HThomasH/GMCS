"""Recordings describe the game exactly and are checked before they reach a page."""

import importlib.util
import json
import re
from base64 import b64decode
from pathlib import Path

import pytest
from scenes import DRONE, play, unit

from gmcs.actions import Action, Direction
from gmcs.replay import ReplayRecorder, parse_replay
from gmcs.simulator import Brain
from gmcs.visualization import render_replay

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "rule_based_match.py"


def embedded(html):
    match = re.search(r'<script id="replay-data" type="application/json">(.*?)</script>', html)
    return json.loads(match.group(1))


@pytest.fixture
def recording():
    """A tank turns toward the enemy that hit it. The enemy then leaves its sight."""
    game = play(unit(0, 0, (5, 2)), unit(1, 1, (5, 4), heading=270), unit(2, 0, (1, 1), DRONE),
                vision_range=3, max_steps=3)
    recorder = ReplayRecorder(game, observers=(0,))
    for actions in ({1: Action.attack(0)}, {0: Action.pivot(Direction.E)},
                    {0: Action.pivot(Direction.W)}):
        game.step(actions)
        recorder.capture([0] if 0 in actions else ())
    return recorder.to_json()


def test_frames_hold_the_state_and_the_view_of_each_observer(recording):
    data = parse_replay(recording)
    first, hit, turned, last = data["frames"]
    assert [u["health"] for u in first["units"]] == [90, 90, 45]
    assert hit["units"][0]["health"] == 45 and hit["pivoted"] == []
    assert hit["observers"]["0"]["incoming_fire_direction"] == "e"
    assert hit["observers"]["0"]["current"] == []
    assert turned["pivoted"] == ["0"] and turned["units"][0]["orientation"] == 90
    assert turned["observers"]["0"]["current"] == ["1"]
    assert b64decode(turned["observers"]["0"]["vision"])[8 * 5 + 4] == 1
    assert last["observers"]["0"]["memory"] == [
        {"id": "1", "team": "1", "cell": [5, 4], "tick": 2}]
    # Team 0 keeps 3 + 2 points and team 1 keeps 3, out of 8.
    assert last["scores"] == {"0": 0.25, "1": -0.25}
    assert first["outcome"] is None and last["outcome"] == {"reason": "time_limit", "winner": "0"}


def test_the_page_embeds_the_recording(recording):
    html = render_replay(recording)
    assert embedded(html) == json.loads(recording) and "__GMCS_REPLAY_DATA__" not in html


def test_recording_a_game_does_not_change_it():
    units = unit(0, 0, (1, 1)), unit(1, 1, (6, 6)), unit(2, 0, (1, 2), DRONE)
    results = []
    for recorded in (False, True):
        game = play(*units, brains=[Brain("squad")] * 3)
        recorder = ReplayRecorder(game, observers=(0, 1, 2)) if recorded else None
        while not game.over:
            game.step(game.decide())
            if recorder:
                recorder.capture()
        results.append((game.tick, game.units))
    assert results[0] == results[1]


def test_capture_follows_every_tick():
    game = play(unit(0, 0, (1, 1)), unit(1, 1, (6, 6)))
    recorder = ReplayRecorder(game)
    with pytest.raises(ValueError, match="once"):
        recorder.capture()
    with pytest.raises(ValueError, match="observers"):
        ReplayRecorder(game, observers=(7,))


@pytest.mark.parametrize("path, value, message", (
    (("version",), 2, "version"), (("rules_revision",), 10, "revision"),
    (("terrain",), [0], "terrain"), (("teams",), ["0"], "team"), (("frames",), [], "frame"),
    (("frames", 1, "tick"), 7, "consecutive"),
    (("frames", 0, "units", 0, "cell"), [9, 0], "unit"),
    (("frames", 0, "units", 0, "orientation"), 360, "unit"),
    (("frames", 0, "scores"), {"0": 1}, "score"),
    (("frames", 0, "observers", "0", "vision"), "AAAA", "vision"),
    (("frames", 0, "observers", "0", "incoming_fire_direction"), "up", "fire"),
    (("frames", 0, "observers"), {}, "same observers"),
    (("frames", 0, "outcome"), {"reason": "draw", "winner": None}, "terminal"),
    (("frames", 1, "pivoted"), ["2"], "drone"),
))
def test_malformed_recordings_are_rejected(recording, path, value, message):
    data = json.loads(recording)
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        render_replay(json.dumps(data))


def test_the_example_match_uses_every_unit_type():
    spec = importlib.util.spec_from_file_location("rule_based_match", EXAMPLE)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    recording, summary = example.run_match()
    assert set(summary["hits"]) == {"tank", "ship", "drone"}
    data = parse_replay(recording)
    assert len(data["frames"]) == summary["ticks"] + 1
    assert data["frames"][-1]["outcome"]["reason"] == summary["outcome"]
