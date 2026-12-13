"""Exercise contact episode accounting and the comparison runner."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from gmcs.actions import Action
from gmcs.interactions import InteractionStatus

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import evaluate_contact_policy as evaluation
finally:
    sys.path.pop(0)


def report(*targets):
    return SimpleNamespace(
        own_unit=SimpleNamespace(team_id=0),
        contacts=tuple(SimpleNamespace(current=current, contact=SimpleNamespace(
            unit_id=target, team_id=1)) for target, current in targets),
    )


def test_episodes_are_per_observer_target_and_end_on_visibility_loss():
    collector = evaluation.ContactEpisodes(0)
    collector.record(0, {3: report((11, True), (12, False))}, {3: Action.idle()}, {})
    collector.record(1, {3: report((11, True), (12, True))}, {3: Action.attack(11)},
                     {3: InteractionStatus.HIT})
    collector.record(2, {3: report((11, False), (12, True))}, {3: Action.attack(12)},
                     {3: InteractionStatus.HIT})
    collector.record(3, {3: report((11, True))}, {3: Action.idle()}, {})
    collector.finish()
    result = collector.result()
    assert result["total"] == {"episodes": 3, "attacks": 2, "hits": 2}
    assert sorted((e["target"], e["start_tick"], e["end_tick"]) for e in result["episodes"]) == [
        (11, 0, 1), (11, 3, 3), (12, 1, 2),
    ]
    assert result["by_unit"][3]["episodes"] == 3


def test_short_run_produces_four_replays_and_traces(tmp_path):
    scenario = replace(evaluation.load_scenario(evaluation.CONFIG), max_steps=2, seeds=(42,))
    output = tmp_path / "run"
    summary = evaluation.run(scenario, output)
    assert len(summary["matches"]) == 4
    for match in summary["matches"]:
        replay = output / match["replay"]
        assert replay.exists() and replay.with_suffix(".json").exists()
        assert len(replay.with_suffix(".jsonl").read_text().splitlines()) == 3
    assert len(json.loads((output / "manifest.json").read_text())["trials"]) == 4


def test_both_pursuit_uses_the_same_policy_on_each_team(tmp_path, monkeypatch):
    scenario = replace(evaluation.load_scenario(evaluation.CONFIG), max_steps=2, seeds=(42,))
    run_play = evaluation.play
    assignments = []

    def observed_play(*args, **kwargs):
        assignments.append((kwargs["treatment_policy"], kwargs["opponent_policy"]))
        return run_play(*args, **kwargs)

    monkeypatch.setattr(evaluation, "play", observed_play)
    output = tmp_path / "both"
    summary = evaluation.run(scenario, output, both_pursuit_seed=42)
    assert len(summary["matches"]) == len(assignments) == 1
    assert isinstance(assignments[0][0], evaluation.ContactPursuitPolicy)
    assert assignments[0][0] is assignments[0][1]
    assert summary["paired"] == []
    replay_path = output / summary["matches"][0]["replay"]
    frames = json.loads(replay_path.with_suffix(".json").read_text())["frames"]
    assert len(frames[0]["observers"]) == 16
