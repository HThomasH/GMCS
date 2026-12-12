"""Pilot launcher inputs and command routing without learning or real run access."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")

from gmcs.individual import experiment  # noqa: E402
from gmcs.units import UnitType  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def launcher(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "pilot_launcher", ROOT / "scripts/run_individual_pilot.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    monkeypatch.setattr(torch, "set_num_interop_threads", Mock())
    monkeypatch.setattr(experiment, "run", Mock())
    return module


def command(monkeypatch, tmp_path, *arguments):
    monkeypatch.setattr(sys, "argv", ["run_individual_pilot.py", "--output",
                                     str(tmp_path), *arguments])


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_pilot_snapshots_settings_and_command(launcher, monkeypatch, tmp_path, seed):
    command(monkeypatch, tmp_path, "--seed", str(seed), "--until", "1")
    launcher.main()
    directory = tmp_path / f"seed-{seed}"
    inputs = directory / "inputs"
    expected = launcher.input_bytes(seed)
    assert {path.name for path in inputs.iterdir()} == {
        "config.yaml", "game.yaml", "units.yaml", "training_map.yaml",
    }
    assert {path.name: path.read_bytes() for path in inputs.iterdir()} == expected
    loaded = experiment.load(inputs / "config.yaml")
    canonical = experiment.load(ROOT / "configs/individual_pilot.yaml")
    assert loaded.opponent_schedule == "rule_mix_v1"
    assert loaded.architecture == canonical.architecture
    assert loaded.scenario.specs == canonical.scenario.specs
    assert loaded.scenario.training_map == canonical.scenario.training_map
    assert loaded.scenario.composition == {
        UnitType.TANK: 4, UnitType.SHIP: 2, UnitType.DRONE: 2,
    }
    assert loaded.scenario.max_steps == 120
    assert loaded.scenario.config.game.time_step == 0.5
    assert loaded.settings.seed == seed
    budgets = {
        "generations": 5, "population_size": 4, "elite_count": 1,
        "gradient_candidates": 1, "epochs": 2, "rollout_episodes": 4,
        "fitness_episodes": 4, "validation_episodes": 6, "test_episodes": 12,
        "history_size": 4, "device": "cpu", "workers": 1,
    }
    for name, value in budgets.items():
        assert getattr(loaded.settings, name) == value
    assert all(path.parent == inputs for path in loaded.inputs.values())
    experiment.run.assert_called_once_with(
        inputs / "config.yaml", directory / "run", resume=False, until=1,
    )
    torch.set_num_threads.assert_called_once_with(1)
    torch.set_num_interop_threads.assert_called_once_with(1)


def test_overwrite_refused_and_resume_checks_inputs(launcher, monkeypatch, tmp_path):
    command(monkeypatch, tmp_path)
    launcher.main()
    directory = tmp_path / "seed-42"
    original = {path.name: path.read_bytes() for path in (directory / "inputs").iterdir()}
    experiment.run.reset_mock()
    with pytest.raises(SystemExit) as failure:
        launcher.main()
    assert failure.value.code == 2
    experiment.run.assert_not_called()
    assert {path.name: path.read_bytes() for path in (directory / "inputs").iterdir()} == original
    (directory / "run").mkdir()
    command(monkeypatch, tmp_path, "--resume", "--until", "3")
    launcher.main()
    experiment.run.assert_called_once_with(
        directory / "inputs/config.yaml", directory / "run", resume=True, until=3,
    )
    experiment.run.reset_mock()
    path = directory / "inputs/units.yaml"
    path.write_bytes(path.read_bytes() + b"\n# altered\n")
    with pytest.raises(SystemExit) as failure:
        launcher.main()
    assert failure.value.code == 2
    experiment.run.assert_not_called()


@pytest.mark.parametrize("arguments", [("--seed", "45"), ("--until", "0"),
                                      ("--until", "6"), ("--resume",)])
def test_invalid_command_creates_no_inputs(launcher, monkeypatch, tmp_path, arguments):
    command(monkeypatch, tmp_path, *arguments)
    with pytest.raises(SystemExit) as failure:
        launcher.main()
    assert failure.value.code == 2
    assert not list(tmp_path.iterdir())
    experiment.run.assert_not_called()
