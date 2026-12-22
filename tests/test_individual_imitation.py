"""Tiny authorized teacher integration and synthetic PPO; no pilot campaign."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from gmcs.actions import Action, Direction  # noqa: E402
from gmcs.erl.opponents import Stream, fixed_pool, held_out  # noqa: E402
from gmcs.erl.population import Candidate  # noqa: E402
from gmcs.erl.ppo import Step, Trajectory, update  # noqa: E402
from gmcs.individual import imitation, training  # noqa: E402
from gmcs.individual.encoding import execution_input  # noqa: E402
from gmcs.individual.experiment import load, restore_head, run  # noqa: E402
from gmcs.individual.matches import references  # noqa: E402
from gmcs.individual.policy import Roster  # noqa: E402
from gmcs.policies import UnitDecisionInput  # noqa: E402
from gmcs.session import GameSession  # noqa: E402
from gmcs.training import Observation  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def tiny_config(tmp_path, revision=10):
    profile = CONFIGS / f"individual_rev{revision}_imitation.yaml"
    data = yaml.safe_load(profile.read_text())
    for key in ("game_config", "unit_config", "training_map"):
        data[key] = str(profile.parent / data[key])
    data["max_steps"] = 2
    data["erl"].update(generations=2, population_size=2, epochs=1,
                       validation_episodes=2, test_episodes=2)
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_raw_mask_goal_free_and_versioned_compatibility(tmp_path):
    config = tiny_config(tmp_path)
    e = load(config)
    assert e.version == 4 and e.architecture.execution_mode == "goal_free"
    assert not e.architecture.train_goals
    state = e.scenario.initial(42)
    session = GameSession(state, rules_revision=10, seed=42, time_step=0.5, max_steps=2)
    uid = state.units[0].unit_id
    inputs = UnitDecisionInput(session.report_for_unit(uid), session.action_mask(uid))
    observation, actions = execution_input(inputs, 8, 2, goal_free=True)
    assert observation.features[-3:] == (0.0, 0.0, 0.0)
    assert observation.mask[1:9] == inputs.mask.moves
    assert any(observation.mask[1:9])
    assert observation.mask[-8:] == inputs.mask.pivots
    teacher_rows = []
    teacher = imitation.TeacherRoster(8, teacher_rows).agent("tank", uid)
    action = teacher.decide(inputs, np.random.default_rng(42), autonomous=True)
    assert actions[teacher_rows[0]["action"]] == action
    assert teacher_rows[0]["mask"][teacher_rows[0]["action"]]
    cue = UnitDecisionInput(replace(inputs.report, incoming_fire_direction=Direction.S,
                                   own_unit=replace(inputs.report.own_unit, orientation=0)),
                            inputs.mask)
    pivot = teacher.decide(cue, np.random.default_rng(42), autonomous=True)
    assert pivot == Action.pivot(Direction.S)
    assert teacher_rows[-1]["features"][-12:-3] == [0, 0, 0, 0, 0, 1, 0, 0, 0]
    roster = Roster(e.architecture, 42, 42)
    agent = roster.agent("tank", uid)
    action = agent.decide(inputs, np.random.default_rng(43), autonomous=True)
    assert inputs.mask.allows(action) and set(agent.last) == {"execution"}
    assert all(not p.requires_grad for model in roster.types.values()
               for p in model.goal.parameters())
    data = yaml.safe_load(config.read_text())
    data["train_goals"] = True
    config.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="Version 4"):
        load(config)


def test_seed_schedule_unsigned_64_and_split_isolation():
    pool = fixed_pool(references(10))
    for root in (0, 42, 2**64 - 1):
        demos = held_out(root, pool, Stream.DEMONSTRATION, 4)
        assert all(0 <= t.seed < 2**64 for t in demos)
        assert len({t.seed for t in demos}) == 4
        for stream in (Stream.ROLLOUT, Stream.FITNESS, Stream.VALIDATION, Stream.TEST):
            assert not {t.seed for t in demos} & {t.seed for t in held_out(root, pool, stream, 4)}


def synthetic_goal_free_learn(settings, scenario, source, version, trials, pool):
    model = deepcopy(source.model)
    for kind, unit in model.types.items():
        frozen = unit.goal.fingerprint()
        head = unit.execution
        obs = Observation((0.2,) * head.encoder.in_features, (True,) * head.actor.out_features)
        action, logp, value = head.act(obs, np.random.default_rng(42))
        label = f"{source.version}/{kind}/execution"
        trajectory = Trajectory(label, head.fingerprint(), "train",
                                (Step(obs, action, logp, value, 0.2),))
        losses = update(head, label, (trajectory,), learning_rate=settings.learning_rate,
                        epochs=settings.epochs, gamma=settings.gamma, clip=settings.clip)
        assert all(np.isfinite(v) for v in losses.values())
        assert frozen == unit.goal.fingerprint()
    return Candidate(version, model), {"episodes": 0, "steps": 0, "optimizer_steps": 3}


@pytest.mark.parametrize("revision", (10, 11))
def test_tiny_teacher_imitation_ppo_resume_and_comparison(tmp_path, monkeypatch, revision):
    torch.set_num_threads(1)
    config = tiny_config(tmp_path, revision)
    e = load(config)
    dataset = imitation.prepare(config, tmp_path / "demos", pairs=2)
    data = imitation.read_dataset(dataset, e)
    assert data["protocol"]["split"] == "train"
    assert {row["side"] for row in data["records"]} == {0, 1}
    assert any(1 <= row["action"] <= 8 for row in data["records"])
    assert all("goal" not in row and "reward" not in row for row in data["records"])
    drone_rows = [r for r in data["records"] if r["kind"] == "drone"]
    assert drone_rows and all(row["mask"][-8:] == [revision == 10] * 8 for row in drone_rows)
    if revision == 11:
        invalid = deepcopy(data)
        row = next(r for r in invalid["records"] if r["kind"] == "drone")
        row["mask"][-8] = True
        with pytest.raises(ValueError, match="illegal pivot"):
            imitation._validate_records(invalid["records"], e, invalid["protocol"])
    with pytest.raises(ValueError, match="Output already"):
        imitation.prepare(config, dataset.parent, pairs=2)
    warm_path = imitation.fit(config, dataset, tmp_path / "warm", epochs=1, learning_rate=0.003)
    warm = imitation.warm_population(e, e.settings, warm_path)
    raw = training.initial(e.settings, e.architecture)
    assert warm.generation == 0 and not warm.history
    for warmed, original in zip(warm.population, raw.population, strict=True):
        for kind in ("tank", "ship", "drone"):
            assert (warmed.model.types[kind].goal.fingerprint()
                    == original.model.types[kind].goal.fingerprint())
            assert (warmed.model.types[kind].execution.fingerprint()
                    != original.model.types[kind].execution.fingerprint())
    monkeypatch.setattr(training, "learn", synthetic_goal_free_learn)
    c_path, d_path = tmp_path / "c", tmp_path / "d"
    run(config, c_path, warm_start=warm_path, until=1)
    resumed = run(config, c_path, warm_start=warm_path, resume=True)
    full = run(config, tmp_path / "full", warm_start=warm_path)
    assert [p.model.fingerprint() for p in resumed.population] == [
        p.model.fingerprint() for p in full.population]
    run(config, d_path)
    for path in (c_path, d_path):
        first = json.loads((path / "generation-1.json").read_text())
        last = json.loads((path / "generation-2.json").read_text())
        assert last["budget"]["optimizer_steps"] == 3
        if revision == 11:
            assert first["seeds"]["fitness"] == last["seeds"]["fitness"]
            assert first["trials"]["fitness"] == last["trials"]["fitness"]
            assert first["trials"]["rollout"] != last["trials"]["rollout"]
            assert first["champion"] == last["champion"]
            opponents = sorted(t["opponent"] for t in last["trials"]["fitness"])
            assert opponents == ["fixed/pursuit"] * 2 + ["fixed/random_attack"] * 2
            assert all(score["mean"] == 0 for score in last["fitness"].values())
            assert e.scenario.rules_revision == 11
    report = imitation.compare(config, warm_path, c_path, d_path, tmp_path / "comparison")
    assert report["optimizer_steps"] == report["ppo_trajectories"] == 0
    assert set(report["metrics"]) == {"A_pursuit", "B_imitation", "C_imitation_ppo", "D_random_ppo"}
    assert report["policies"]["B_imitation"]["selection"] == "predeclared_initial_slot_0"
    assert len(report["paired_C_minus_D"]["matches"]) == 4
    assert report["paired_C_minus_D"]["scores"] == [
        c - d for c, d in zip(report["metrics"]["C_imitation_ppo"]["scores"],
                              report["metrics"]["D_random_ppo"]["scores"], strict=True)]
    for metric in report["metrics"].values():
        assert metric["episodes"] == 4
        assert {m["side"] for m in metric["matches"]} == {0, 1}
        assert set(metric["by_opponent"]) == {"fixed/pursuit", "fixed/random_attack"}
        assert all("first_legal_attack_tick" in m for m in metric["matches"])
        assert metric["contact_conversion"] == {
            "episodes": 0, "attack_rate": None, "hit_rate": None,
        }
    with pytest.raises(ValueError, match="Cannot resume"):
        run(config, c_path, resume=True)
    legacy_mode = Roster(replace(e.architecture, execution_mode="goal_conditioned"), 1, 2)
    with pytest.raises(ValueError, match="Incompatible"):
        restore_head(c_path / "tank-execution.pt", legacy_mode.types["tank"], "execution")
    with pytest.raises(ValueError, match="Incompatible"):
        imitation.warm_population(e, replace(e.settings, seed=43), warm_path)


def test_dataset_rejects_illegal_label_and_heldout_schedule(tmp_path):
    config = tiny_config(tmp_path)
    e = load(config)
    dataset = imitation.prepare(config, tmp_path / "demos", pairs=2)
    data = imitation.read_dataset(dataset, e)
    invalid = deepcopy(data)
    invalid["records"][0]["mask"][invalid["records"][0]["action"]] = False
    with pytest.raises(ValueError, match="illegal"):
        imitation._validate_records(invalid["records"], e, invalid["protocol"])
    invalid = deepcopy(data)
    invalid["protocol"]["trials"][0]["seed"] = str(held_out(42, fixed_pool(references(10)),
                                                          Stream.TEST, 2)[0].seed)
    with pytest.raises(ValueError, match="held-out"):
        imitation._validate_records(invalid["records"], e, invalid["protocol"])
    with pytest.raises(ValueError, match="Missing"):
        imitation._validate_records([r for r in data["records"] if r["side"] == 0],
                                    e, data["protocol"])
    dataset.write_text(dataset.read_text() + " ")
    with pytest.raises(ValueError, match="checksum"):
        imitation.read_dataset(dataset, e)
