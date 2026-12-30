"""Verify revision 10 inference, isolation and synthetic optimizer checkpoints."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from gmcs.actions import Action, Direction  # noqa: E402
from gmcs.communication import Controller, Instruction  # noqa: E402
from gmcs.erl.collection import Trial  # noqa: E402
from gmcs.erl.opponents import Stream, fixed_pool, held_out, training_pool  # noqa: E402
from gmcs.erl.population import Candidate  # noqa: E402
from gmcs.erl.ppo import Step, Trajectory, update  # noqa: E402
from gmcs.game_state import GameState, TeamState  # noqa: E402
from gmcs.goals import Goal  # noqa: E402
from gmcs.individual import training  # noqa: E402
from gmcs.individual.encoding import encode, execution_input  # noqa: E402
from gmcs.individual.experiment import evaluate_only, load, restore_head, run  # noqa: E402
from gmcs.individual.matches import collect, play, references  # noqa: E402
from gmcs.individual.opponents import contact_mix_v1  # noqa: E402
from gmcs.individual.policy import Roster  # noqa: E402
from gmcs.policies import UnitDecisionInput  # noqa: E402
from gmcs.session import GameSession  # noqa: E402
from gmcs.training import Observation  # noqa: E402
from gmcs.units import UnitState, UnitType  # noqa: E402

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "individual_rev10.yaml"


def short_config(tmp_path):
    data = yaml.safe_load(CONFIG.read_text())
    for key in ("game_config", "unit_config", "training_map"):
        data[key] = str(CONFIG.parent / data[key])
    data["max_steps"] = 2
    data["erl"].update(generations=2, population_size=2, epochs=1,
                       validation_episodes=2, test_episodes=2)
    path = tmp_path / "short.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_fixed_map_pilot_and_distinct_paired_seeds():
    experiment = load(CONFIG)
    scenario = experiment.scenario
    assert experiment.architecture.policy_schema == 2 and scenario.rules_revision == 10
    assert scenario.max_steps == 360 and scenario.config.game.time_step == 0.5
    assert scenario.specs[UnitType.SHIP].health == 200
    assert tuple(scenario.composition.values()) == (4, 2, 2)
    assert len({scenario.terrain_for(1, s)[2] for s in ("train", "validation", "test")}) == 1
    fixed = fixed_pool(references(10))
    state = training.initial(experiment.settings, experiment.architecture)
    pool = training_pool(fixed, state.population, (), bind=lambda roster: roster.agent)
    rollout = contact_mix_v1(experiment.settings, pool, Stream.ROLLOUT, 1, 4)
    fitness = contact_mix_v1(experiment.settings, pool, Stream.FITNESS, 1, 4)
    validation = held_out(42, fixed, Stream.VALIDATION, 4)
    test = held_out(42, fixed, Stream.TEST, 8)
    assert {t.opponent for t in rollout[:2]} == set(fixed)
    assert all(t.opponent.startswith("current/") for t in rollout[2:])
    assert len({t.seed for t in (*rollout, *fitness, *validation, *test)}) == 20
    evaluation = held_out(42, fixed, Stream.DEMONSTRATION, 4)
    assert len({t.seed for t in (*rollout, *fitness, *validation, *test, *evaluation)}) == 24
    assert {t.opponent for t in validation} == {t.opponent for t in test} == set(fixed)


def test_masked_pivot_private_cue_and_next_tick_retaliation():
    e = load(CONFIG)
    scenario = e.scenario
    tank = UnitType.TANK
    state = GameState(
        scenario.training_map, scenario.specs, (TeamState(0), TeamState(1)),
        (UnitState(0, 0, tank, (15, 14), 0, 90),
         UnitState(1, 1, tank, (15, 16), 270, 90)),
    )
    game = GameSession(state, seed=3, time_step=0.5, max_steps=4, rules_revision=10,
                       controllers=(Controller(2, 0),), assignments={0: 2})
    game.set_instruction(2, 0, Instruction(Goal.hold()))
    roster = Roster(e.architecture, 1, 2)
    agent = roster.agent("tank", 0)
    mask = game.action_mask(0)
    report = game.report_for_unit(0)
    assert not mask.targets
    assert encode(UnitDecisionInput(report, mask), 8, 2)[-9:] == (1, 0, 0, 0, 0, 0, 0, 0, 0)
    obs, actions = execution_input(UnitDecisionInput(report, mask), 8, 2)
    pivot = actions.index(Action.pivot(Direction.E))
    assert (len(obs.features), len(actions)) == (158, 25)
    assert all(obs.mask[-8:])
    mask_no_pivot = replace(mask, pivots=(False,) * 8)
    assert not any(execution_input(UnitDecisionInput(report, mask_no_pivot), 8, 2)[0].mask[-8:])

    def prefer(index):
        with torch.no_grad():
            agent.model.execution.actor.weight.zero_()
            agent.model.execution.actor.bias.zero_()
            agent.model.execution.actor.bias[index] = 100

    prefer(pivot)
    rng = np.random.default_rng(42)
    selected = game.decide_unit_action(0, {tank: agent}, rng)
    assert selected == Action.pivot(Direction.E)
    assert set(agent.last) == {"execution"}
    assert not any(agent.last["execution"].observation.mask[1:9])
    game.step({0: selected, 1: Action.attack(0)})
    report = game.report_for_unit(0)
    mask = game.action_mask(0)
    assert report.own_unit.position == (15, 14) and report.own_unit.health == 45
    assert encode(UnitDecisionInput(report, mask), 8, 2)[-9:] == (0, 0, 0, 1, 0, 0, 0, 0, 0)
    assert game.report_for_unit(1).incoming_fire_direction is None
    assert roster.agent("tank", 1).last == {}
    prefer(execution_input(UnitDecisionInput(report, mask), 8, 2)[1].index(Action.attack(1)))
    assert game.decide_unit_action(0, {tank: agent}, rng) == Action.attack(1)
    assert game.step({0: Action.attack(1)}).state.get_unit(1).health == 45
    assert game.report_for_unit(0).incoming_fire_direction is None


def test_rev10_collects_fresh_experience_only_in_train(tmp_path):
    e = load(short_config(tmp_path))
    candidate = training.initial(e.settings, e.architecture).population[0]
    fixed = fixed_pool(references(10))
    trial = Trial(42, "fixed/pursuit")
    for split in ("train", "validation", "test"):
        results = collect(e.scenario, candidate, split, (trial,), fixed, 1,
                          training=split == "train")
        assert [m.side for m in results] == [0, 1]
        assert all(bool(m.trajectories) == (split == "train") for m in results)
        assert all(m.metrics is not None and sum(m.rewards) == m.score for m in results)
    with pytest.raises(ValueError, match="Only training"):
        play(e.scenario, candidate, "test", trial, fixed[trial.opponent], 0, training=True)
    with pytest.raises(ValueError, match="incompatible"):
        play(replace(e.scenario, rules_revision=9), candidate, "train", trial,
             fixed[trial.opponent], 0)


def test_inference_entry_archives_balanced_validation(tmp_path):
    result = evaluate_only(short_config(tmp_path), tmp_path / "inference", seed=43)
    assert result["optimizer_steps"] == 0
    assert result["protocol"]["settings"]["seed"] == 43
    assert result["protocol"]["terrain_protocol"] == "fixed_all_splits"
    assert [m["side"] for m in result["metrics"]["matches"]] == [0, 1, 0, 1]
    assert set(result["metrics"]["by_opponent"]) == {"fixed/pursuit", "fixed/random_attack"}


def synthetic_learn(settings, scenario, source, version, trials, pool):
    """Rebuild the update batch from a synthetic observation for every head."""
    from copy import deepcopy

    model = deepcopy(source.model)
    count = 0
    for kind, unit in model.types.items():
        for component, head in unit.named_children():
            obs = Observation((0.2,) * head.encoder.in_features, (True,) * head.actor.out_features)
            choice, logp, value = head.act(obs, np.random.default_rng(42))
            label = f"{source.version}/{kind}/{component}"
            batch = (Trajectory(label, head.fingerprint(), "train",
                                (Step(obs, choice, logp, value, 0.2),)),)
            losses = update(head, label, batch, learning_rate=settings.learning_rate,
                            epochs=settings.epochs, gamma=settings.gamma, clip=settings.clip)
            assert all(np.isfinite(v) for v in losses.values())
            count += settings.epochs
    assert source.model.fingerprint() != model.fingerprint()
    return Candidate(version, model), {"episodes": 0, "steps": 0, "optimizer_steps": count}


def test_resume_and_reject_cross_schema_heads(tmp_path, monkeypatch):
    path = short_config(tmp_path)
    monkeypatch.setattr(training, "learn", synthetic_learn)
    e = load(path)
    paused = tmp_path / "paused"
    run(path, paused, until=1)
    first = json.loads((paused / "generation-1.json").read_text())
    assert "test" not in first
    assert first["budget"]["optimizer_steps"] == 6
    resumed = run(path, paused, resume=True)
    full = run(path, tmp_path / "full")
    assert [p.model.fingerprint() for p in resumed.population] == [
        p.model.fingerprint() for p in full.population
    ]
    manifest = json.loads((paused / "manifest.json").read_text())["protocol"]
    assert manifest["game_revision"] == 10 and manifest["architecture"]["policy_schema"] == 2
    assert (paused / "units.yaml").read_bytes() == (CONFIG.parent / "units_rev10.yaml").read_bytes()
    export = paused / "tank-execution.pt"
    roster = Roster(e.architecture, 12, 21)
    restore_head(export, roster.types["tank"], "execution")
    assert roster.types["tank"].execution.fingerprint() == (
        full.population[0].model.types["tank"].execution.fingerprint()
    )
    legacy = Roster(replace(e.architecture, policy_schema=1), 12, 21)
    with pytest.raises(ValueError, match="Incompatible"):
        restore_head(export, legacy.types["tank"], "execution")
    with pytest.raises(ValueError, match="Cannot resume"):
        run(path, paused, resume=True, seed=43)
