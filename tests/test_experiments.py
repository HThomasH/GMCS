import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

from numpy.random import PCG64, Generator

from gmcs.config import load_config
from gmcs.experiments import plan_trials

EXAMPLE = Path(__file__).resolve().parents[1] / "configs" / "example.yaml"


def test_each_replicate_pairs_all_modes_on_one_scenario():
    config = load_config(EXAMPLE)
    trials = list(plan_trials(config))
    for replicate in range(config.experiment.replicates):
        group = [trial for trial in trials if trial.replicate == replicate]
        assert [trial.mode for trial in group] == list(config.experiment.modes)
        assert len({trial.scenario_seed for trial in group}) == 1
        assert len({trial.policy_seed for trial in group}) == len(group)
    assert len({trial.scenario_seed for trial in trials}) == config.experiment.replicates


def test_selecting_or_reordering_modes_preserves_assignments():
    config = load_config(EXAMPLE)
    modes = config.experiment.modes
    expected = list(plan_trials(config))
    for selected in (modes[::-1], modes[:1]):
        subset = replace(config, experiment=replace(config.experiment, modes=selected))
        assert set(plan_trials(subset)) == {trial for trial in expected if trial.mode in selected}


def test_root_seed_controls_numpy_replay():
    config = load_config(EXAMPLE)
    first = next(plan_trials(config))
    repeat = next(plan_trials(config))
    other = replace(config, experiment=replace(config.experiment, seed=43))
    assert next(plan_trials(other)).scenario_seed != first.scenario_seed
    assert Generator(PCG64(first.scenario_seed)).bytes(32) == (
        Generator(PCG64(repeat.scenario_seed)).bytes(32)
    )


def test_cli_reports_the_api_plan_headlessly(tmp_path):
    output = subprocess.run(
        [sys.executable, "-m", "gmcs", str(EXAMPLE)],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    assert [json.loads(row) for row in output.stdout.splitlines()] == [
        asdict(trial) for trial in plan_trials(load_config(EXAMPLE))
    ]


def test_cli_rejects_an_invalid_plan_without_partial_output(tmp_path):
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("version: 0\n", encoding="utf-8")
    output = subprocess.run(
        [sys.executable, "-m", "gmcs", str(invalid)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert output.returncode == 2
    assert output.stdout == ""
    assert "gmcs:" in output.stderr
