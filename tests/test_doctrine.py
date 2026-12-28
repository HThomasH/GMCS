"""Doctrine neutrality, its effect on decisions and reproducible evolution."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from test_tactical_policy import CATALOG, contact, observation

from gmcs.actions import Action, ActionKind, Direction
from gmcs.doctrine_training import (
    SCRIPTED,
    decode,
    encode,
    load,
    play,
    read_history,
    roster_data,
    roster_from_data,
    run,
)
from gmcs.tactical_policy import DOCTRINE_BOUNDS, Doctrine, TacticalPolicy
from gmcs.units import UnitType

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "doctrine_rev11.yaml"
SPEC = importlib.util.spec_from_file_location(
    "evaluate_doctrine", ROOT / "scripts" / "evaluate_doctrine.py")
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


def ally(position):
    memory = contact(position, uid=1)
    return replace(memory, contact=replace(memory.contact, team_id=0))


def actions(doctrine, inputs, count=20):
    return [TacticalPolicy(CATALOG, doctrine).decide(
        inputs, np.random.default_rng(seed), autonomous=True) for seed in range(count)]


def small_config(tmp_path, **changes):
    data = yaml.safe_load(CONFIG.read_text())
    for key in ("game_config", "unit_config", "training_map"):
        data[key] = str(CONFIG.parent / data[key])
    data["max_steps"] = 3
    data["evolution"].update(generations=2, population_size=3, elite_count=2,
                             tactical_fixtures=1)
    data["evolution"].update(changes.pop("evolution", {}))
    data.update(changes)
    path = tmp_path / "doctrine.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_vector_round_trip_keeps_the_scripted_policy():
    assert decode(encode(SCRIPTED)) == SCRIPTED
    assert roster_from_data(json.loads(json.dumps(roster_data(SCRIPTED)))) == SCRIPTED
    assert set(DOCTRINE_BOUNDS) == set(Doctrine.__dataclass_fields__)


def test_a_lone_unit_waits_for_an_ally_before_exploring():
    # Worked example: with regroup at 0.95 a tank alone waits on most ticks.
    # A visible ally two cells away releases it.
    doctrine = Doctrine(regroup=0.95)
    waits = [action == Action.idle() for action in actions(doctrine, observation())]
    assert sum(waits) >= 15
    assert all(a.kind is ActionKind.MOVE for a in actions(doctrine, observation(ally((6, 8)))))
    assert all(a.kind is ActionKind.MOVE for a in actions(Doctrine(), observation()))


def test_waiting_ends_with_patience_and_never_delays_a_shot():
    doctrine = Doctrine(regroup=0.95, pace=0.95, patience=20)
    assert all(a.kind is ActionKind.MOVE for a in actions(doctrine, observation(tick=20)))
    patient = replace(doctrine, patience=360)
    enemy = observation(contact((6, 4), health=45), targets=(10,))
    assert set(actions(patient, enemy)) == {Action.attack(10)}


def test_restraint_holds_instead_of_chasing():
    distant = observation(contact((6, 1)), moves=(Direction.W,))
    assert set(actions(Doctrine(restraint=1.0), distant)) == {Action.idle()}
    assert set(actions(Doctrine(), distant)) == {Action.move(Direction.W)}


@pytest.mark.parametrize("change", (
    {"regroup": 1.0}, {"group_size": 0}, {"pace": float("nan")}, {"caution": "high"},
))
def test_doctrine_values_are_bounded(change):
    with pytest.raises((TypeError, ValueError)):
        Doctrine(**change)


def test_a_play_is_reproducible_and_seats_mirror(tmp_path):
    experiment = load(small_config(tmp_path, max_steps=40))
    seen = []
    first = play(experiment, SCRIPTED, None, 5, 0,
                 observe=lambda session, state, event: seen.append(session.tick))
    assert first == play(experiment, SCRIPTED, None, 5, 0)
    assert seen == list(range(len(seen)))


def test_evolution_resumes_identically_and_starts_scripted(tmp_path):
    config = small_config(tmp_path)
    run(config, tmp_path / "a", 42, until=1)
    resumed = run(config, tmp_path / "a", 42, resume=True)
    assert resumed == run(config, tmp_path / "b", 42) == read_history(tmp_path / "b")
    assert roster_from_data(resumed[0]["roster"]) == SCRIPTED
    assert resumed[1]["samples"][0] == resumed[0]["mean"]
    assert len(resumed[1]["scores"][0]) == 4
    with pytest.raises(ValueError, match="resume"):
        run(config, tmp_path / "a", 43, resume=True)
    with pytest.raises(FileExistsError):
        run(config, tmp_path / "a", 42)


def test_evaluation_reports_both_seats(tmp_path):
    config = small_config(tmp_path)
    run(config, tmp_path / "run", 42)
    result = evaluation.evaluate(
        config, tmp_path / "run", tmp_path / "result.json", tactical=2, pursuit=1)
    assert len(result["trained_vs_tactical"]["scores"]) == 4
    assert len(result["trained_vs_tactical"]["by_seat"]) == 2
    assert {"trained_vs_pursuit", "tactical_vs_pursuit"} <= set(result)
    with pytest.raises(FileExistsError):
        evaluation.evaluate(config, tmp_path / "run", tmp_path / "result.json",
                            tactical=1, pursuit=0)


@pytest.mark.parametrize("change", (
    {"version": 2}, {"game_revision": 10}, {"max_steps": 0}, {"extra": 1},
    {"evolution": {"elite_count": 3}}, {"evolution": {"step": 0.0}},
    {"evolution": {"generations": True}}, {"evolution": {"unknown": 1}},
))
def test_invalid_experiments_are_rejected(tmp_path, change):
    with pytest.raises(ValueError):
        load(small_config(tmp_path, **change))


def test_untrained_types_cover_the_catalog():
    assert set(SCRIPTED) == set(UnitType)
