"""Verify the approved inputs and paired behavior experiment entry point."""

import importlib.util
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from numpy.random import default_rng

from gmcs.actions import Action, ActionMask, Direction
from gmcs.config import load_unit_setup
from gmcs.engine import GameEngine
from gmcs.policies import UnitDecisionInput
from gmcs.replay import parse_replay
from gmcs.scoring import EpisodeScoring
from gmcs.units import UnitType

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/evaluate_revision10.py"
SPEC = importlib.util.spec_from_file_location("evaluate_revision10", SCRIPT)
evaluation = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = evaluation
SPEC.loader.exec_module(evaluation)


def test_approved_schedule_preserves_other_unit_attributes():
    scenario = evaluation.load_scenario(evaluation.CONFIG)
    old_specs, composition = load_unit_setup(ROOT / "configs/units_fixed.yaml")
    assert scenario.max_steps * scenario.time_step == 180
    expected = {
        UnitType.TANK: (90, 45, 4.5, 3),
        UnitType.SHIP: (200, 20, 3, 4),
        UnitType.DRONE: (45, 12, 1, 3),
    }
    for kind, (health, damage, seconds, reach) in expected.items():
        spec = scenario.initial.specs[kind]
        assert 1 / spec.attack_frequency == seconds
        assert spec == replace(
            old_specs[kind], health=health, damage=damage,
            attack_frequency=1 / seconds, interaction_range=reach,
        )
    for team in scenario.initial.teams:
        assert Counter(u.unit_type for u in scenario.initial.units_for_team(team.team_id)) == (
            composition
        )


@pytest.mark.parametrize(
    "kind,direction,legal_attack,respond,expected",
    [
        (UnitType.TANK, Direction.S, True, True, Action.attack(12)),
        (UnitType.TANK, Direction.S, False, True, Action.pivot(Direction.S)),
        (UnitType.TANK, Direction.N, False, True, Action.move(Direction.E)),
        (UnitType.DRONE, Direction.S, False, True, Action.move(Direction.E)),
        (UnitType.TANK, Direction.S, False, False, Action.move(Direction.E)),
    ],
)
def test_contact_policy_uses_report_and_mask_only(kind, direction, legal_attack, respond, expected):
    report = SimpleNamespace(
        own_unit=SimpleNamespace(unit_type=kind, orientation=0),
        own_spec=SimpleNamespace(field_of_view=120),
        incoming_fire_direction=direction,
    )
    mask = ActionMask(
        moves=tuple(d == Direction.E for d in Direction),
        target_ids=(12,), attacks=(legal_attack,), idle=True, pivots=(True,) * 8,
    )
    action = evaluation.ContactPolicy(respond).decide(
        UnitDecisionInput(report, mask), default_rng(3), autonomous=True,
    )
    assert action == expected


def test_short_paired_run_writes_playable_replays_and_action_traces(tmp_path):
    scenario = replace(evaluation.load_scenario(evaluation.CONFIG), max_steps=2, seeds=(42,))
    output = tmp_path / "evaluation"
    summary = evaluation.run(scenario, output)
    assert len(summary["matches"]) == 4 and len(summary["paired"]) == 2
    assert set((m["treatment_team"], m["rules_revision"]) for m in summary["matches"]) == {
        (0, 9), (0, 10), (1, 9), (1, 10),
    }
    for result in summary["matches"]:
        html = output / result["replay"]
        replay = parse_replay(html.with_suffix(".json").read_text())
        assert replay["version"] == result["rules_revision"] - 8
        assert len(replay["frames"]) == 3 and len(replay["frames"][0]["observers"]) == 8
        assert "__GMCS_REPLAY_DATA__" not in html.read_text(encoding="utf-8")
        metadata, *ticks = map(json.loads, html.with_suffix(".jsonl").read_text().splitlines())
        engine = GameEngine(
            scenario.initial, seed=metadata["engine_seed"], time_step=metadata["time_step"],
            max_steps=metadata["max_steps"], rules_revision=metadata["rules_revision"],
        )
        for event in ticks:
            actual = engine.step({int(uid): Action(**action)
                                  for uid, action in event["actions"].items()})
            assert event["outcomes"] == {str(uid): outcome
                                         for uid, outcome in actual.event.outcomes.items()}
        assert EpisodeScoring.from_initial_state(scenario.initial).scores(engine.state) == (
            result["scores"]
        )
    inputs = output / "inputs"
    for source in scenario.inputs:
        assert (inputs / source.name).read_bytes() == source.read_bytes()
    with pytest.raises(FileExistsError):
        evaluation.run(scenario, output)
