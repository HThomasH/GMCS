"""Synthetic-checkpoint tests: never run the real pilot or read its original scores."""

import importlib.util
import json
import sys
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")

from gmcs.erl.checkpoint import save  # noqa: E402
from gmcs.individual.experiment import load  # noqa: E402
from gmcs.individual.matches import Match  # noqa: E402
from gmcs.individual.training import initial  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("fixed_pilot_eval",
                                             ROOT / "scripts" / "evaluate_fixed_pilot.py")
evaluation = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = evaluation
SPEC.loader.exec_module(evaluation)


@pytest.fixture
def pilot(tmp_path):
    root = tmp_path / "pilot"
    directory = root / "seed-42" / "run"
    directory.mkdir(parents=True)
    config = yaml.safe_load((ROOT / "configs" / "individual_fixed.yaml").read_text())
    for key, name in (("game_config", "game.yaml"), ("unit_config", "units.yaml"),
                      ("training_map", "training_map.yaml")):
        (directory / name).write_bytes((ROOT / "configs" / config[key]).read_bytes())
        config[key] = name
    config["opponent_schedule"] = "rule_mix_v1"
    config["erl"].update(generations=5, population_size=4, rollout_episodes=4,
                        fitness_episodes=4, validation_episodes=6, test_episodes=12)
    (directory / "config.yaml").write_text(yaml.safe_dump(config))
    experiment = load(directory / "config.yaml")
    digest = sha256()
    source = ROOT / "src" / "gmcs"
    for path in sorted(source.rglob("*.py")):
        digest.update(path.relative_to(source).as_posix().encode())
        digest.update(path.read_bytes())
    protocol = {
        "settings": asdict(experiment.settings), "task": "gmcs-individual-v2",
        "game_revision": 9, "max_steps": 120,
        "architecture": {**asdict(experiment.architecture),
                         "train_types": list(experiment.architecture.train_types)},
        "opponent_schedule": "rule_mix_v1", "package_digest": digest.hexdigest(),
        "inputs_sha256": {name: sha256(path.read_bytes()).hexdigest()
                          for name, path in experiment.inputs.items()},
        "references": ["fixed/random", "fixed/rule", "fixed/stationary"],
        "training_map": {"sha256": evaluation.MAP_SHA256, "generation_seed": None,
                         "size": 32, "starts": [[25, 15], [5, 15]]},
    }
    (directory / "manifest.json").write_text(json.dumps({"protocol": protocol}))
    state = initial(experiment.settings, experiment.architecture)
    for generation in (1, 5):
        save(directory / f"generation-{generation}.pt", replace(state, generation=generation),
             protocol)
    return root


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_balanced_new_trials_and_reserved_disjoint_seed_space(seed):
    plans = evaluation.trial_plan(seed)
    assert plans == evaluation.trial_plan(seed)
    used = set()
    for split, expected in (("validation", 2), ("test", 4)):
        assert Counter(t.opponent for t in plans[split]) == {
            "fixed/rule": expected, "fixed/random": expected, "fixed/stationary": expected,
        }
        for trial in plans[split]:
            assert trial.seed >> 61 == 7
            assert trial.seed not in used
            used.add(trial.seed)
    assert len(used) == 18
    other_seed = 43 if seed != 43 else 44
    assert used.isdisjoint(t.seed for p in evaluation.trial_plan(other_seed).values() for t in p)


def test_archived_checkpoint_loading_and_original_seed_reconstruction(pilot):
    experiment, protocol, states, hashes = evaluation.read_pilot(pilot, 42)
    assert set(states) == {1, 5}
    assert states[1].population[0].version == "init-0"
    assert (states[5].population[0].model.fingerprint()
            == states[1].population[0].model.fingerprint())
    assert "generation-1.pt" in hashes and "generation-5.pt" in hashes
    original = evaluation.original_trial_seeds(experiment.settings)
    new = {t.seed for p in evaluation.trial_plan(42).values() for t in p}
    assert len(original) == 58
    assert original.isdisjoint(new)
    scenario = evaluation.FixedEvaluationScenario(**evaluation.asdict_scenario(experiment.scenario))
    for split in ("validation", "test"):
        terrain, generation_seed, digest = scenario.terrain_for(123, split)
        assert terrain is experiment.scenario.training_map
        assert generation_seed is None and digest == evaluation.MAP_SHA256
    with pytest.raises(ValueError, match="validation/test"):
        scenario.terrain_for(123, "train")


@pytest.mark.parametrize("corruption", ["yaml", "source", "fingerprint", "generation"])
def test_corrupt_inputs_source_and_checkpoints_rejected(pilot, corruption):
    directory = pilot / "seed-42" / "run"
    if corruption == "yaml":
        with (directory / "units.yaml").open("a") as file:
            file.write("\n# Changed input\n")
    elif corruption == "source":
        path = directory / "manifest.json"
        data = json.loads(path.read_text())
        data["protocol"]["package_digest"] = "different"
        path.write_text(json.dumps(data))
    else:
        path = directory / "generation-5.pt"
        data = torch.load(path, weights_only=True)
        if corruption == "fingerprint":
            data["population"][0]["fingerprint"] = "invalid"
        else:
            data["generation"] = 4
        torch.save(data, path)
    with pytest.raises(ValueError):
        evaluation.read_pilot(pilot, 42)


def test_diagnostic_pairing_freezing_audit_and_no_original_scores(pilot, tmp_path, monkeypatch):
    calls = []
    directory = pilot / "seed-42" / "run"
    before = {path.name: sha256(path.read_bytes()).hexdigest() for path in directory.iterdir()}
    read_text = Path.read_text

    def forbid_metrics(path, *args, **kwargs):
        assert not path.name.startswith("generation-")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", forbid_metrics)

    def collect(scenario, champion, split, trials, pool, workers, *, training):
        assert not training and not torch.is_grad_enabled()
        assert all(not parameter.requires_grad for parameter in champion.model.parameters())
        assert scenario.terrain_for(42, split)[2] == evaluation.MAP_SHA256
        calls.append((champion.version, split, trials))
        return tuple(Match(t.opponent, side, None, evaluation.MAP_SHA256, 0.1,
                           (0.0, 0.1, 0.0), {"idle": 3}, {})
                     for t in trials for side in (0, 1))

    monkeypatch.setattr(evaluation, "collect", collect)
    output = tmp_path / "evaluation"
    result = evaluation.evaluate(pilot, output, 42)
    assert [split for _, split, _ in calls] == ["validation", "validation", "test"]
    assert calls[0][2] == calls[1][2]
    assert result["audit"]["matches"] == 48
    assert result["audit"]["optimizer_steps"] == 0
    assert not result["audit"]["original_scores_read"]
    assert result["metrics"]["generation-1/validation"]["matches"][0]["reward_ticks"] == [2]
    assert (output / "seed-42" / "evaluation.json").exists()
    assert before == {path.name: sha256(path.read_bytes()).hexdigest()
                      for path in directory.iterdir()}
    with pytest.raises(FileExistsError):
        evaluation.evaluate(pilot, output, 42)


def test_mutated_weights_rejected_without_writing_output(pilot, tmp_path, monkeypatch):
    def mutate(scenario, champion, *args, **kwargs):
        next(champion.model.parameters()).add_(1)
        return ()

    monkeypatch.setattr(evaluation, "collect", mutate)
    output = tmp_path / "evaluation"
    with pytest.raises(RuntimeError, match="isolation"):
        evaluation.evaluate(pilot, output, 42)
    assert not output.exists()


def test_output_cannot_touch_pilot_and_seed_is_validated(pilot):
    for output in (pilot, pilot / "evaluation", pilot.parent):
        with pytest.raises(ValueError, match="separate"):
            evaluation.evaluate(pilot, output, 42)
    with pytest.raises(ValueError, match="seed"):
        evaluation.evaluate(pilot, pilot.parent / "evaluation", 45)
