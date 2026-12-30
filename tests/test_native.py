"""The compiled replica must play the same matches as the Python modules."""

import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not any(map(shutil.which, ("cc", "gcc", "clang"))):
    pytest.skip("The native simulator needs a C compiler", allow_module_level=True)

from gmcs.erl.collection import Trial  # noqa: E402
from gmcs.erl.ppo import update  # noqa: E402
from gmcs.individual.experiment import load  # noqa: E402
from gmcs.individual.matches import RandomAttackPolicy, collect, tactical_references  # noqa: E402
from gmcs.individual.training import initial  # noqa: E402

CONFIG = Path(__file__).resolve().parents[1] / "configs/individual_rev11_tactical_ppo.yaml"


def roster(experiment, base, seed, scale=0.5):
    """Give a network random output weights, so that it uses every maneuver."""
    candidate = initial(replace(experiment.settings, seed=seed),
                        replace(experiment.architecture, base_policy=base),
                        experiment.scenario.specs).population[0]
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for model in candidate.model.types.values():
            for layer in (model.execution.actor, model.execution.critic):
                layer.weight.copy_(scale * torch.randn(layer.weight.shape, generator=generator))
    return candidate


@pytest.fixture(scope="module")
def setting():
    torch.set_num_threads(1)
    experiment = load(CONFIG)
    pool = {f"fixed/{name}": policy for name, policy in
            tactical_references(experiment.scenario.specs, "squad").items()}
    pool["fixed/network"] = roster(experiment, "tactical", 5).model.agent
    return experiment, pool


def both(experiment, candidate, trials, pool, **options):
    scenario = experiment.scenario
    return (collect(scenario, candidate, "train", trials, pool, 1, **options),
            collect(replace(scenario, native=True), candidate, "train", trials, pool, 2, **options))


def compare(python, native):
    assert len(python) == len(native) == 2
    for expected, match in zip(python, native, strict=True):
        for name in ("opponent", "side", "layout", "score", "rewards", "actions", "metrics"):
            assert getattr(match, name) == getattr(expected, name), name
        assert list(match.trajectories) == list(expected.trajectories)
        for key, arrays in match.trajectories.items():
            steps = expected.trajectories[key].steps
            assert arrays.tail_rewards == expected.trajectories[key].tail_rewards
            assert arrays.actions.tolist() == [step.action for step in steps]
            assert arrays.rewards.tolist() == [step.reward for step in steps]
            assert (arrays.masks == [step.observation.mask for step in steps]).all()
            features = np.array([step.observation.features for step in steps], np.float32)
            assert (arrays.features == features).all()
            np.testing.assert_allclose(arrays.log_probs, [s.log_prob for s in steps], atol=1e-5)
            np.testing.assert_allclose(arrays.values, [s.value for s in steps], atol=1e-5)


@pytest.mark.parametrize(("opponent", "seed"), (
    ("squad", 101), ("tactical", 102), ("pursuit", 103), ("network", 104),
))
def test_matches_are_identical(setting, opponent, seed):
    experiment, pool = setting
    candidate = roster(experiment, "squad", seed)
    python, native = both(experiment, candidate, [Trial(seed, f"fixed/{opponent}")], pool,
                          training=True)
    compare(python, native)


@pytest.fixture(scope="module")
def leaders(setting):
    """A hive and independent units, both with random weights, so that they try every order."""
    experiment, pool = setting
    result = {}
    for command in ("hive", "independent"):
        architecture = replace(
            experiment.architecture, execution_mode="command", command=command,
            maneuver_ticks=0, base_policy="squad", rule_exploration=0.3)
        result[command] = roster(replace(experiment, architecture=architecture), "squad", 11, 0.2)
    return result, {**pool, **{f"fixed/{k}": v.model.agent for k, v in result.items()}}


@pytest.mark.parametrize(("command", "opponent", "seed"), (
    ("hive", "squad", 201), ("hive", "independent", 202), ("hive", "hive", 203),
    ("independent", "network", 204), ("independent", "hive", 205),
))
def test_command_matches_are_identical(setting, leaders, command, opponent, seed):
    experiment, _ = setting
    candidates, pool = leaders
    compare(*both(experiment, candidates[command], [Trial(seed, f"fixed/{opponent}")], pool,
                  training=True))


def test_array_trajectories_give_the_same_update(setting):
    experiment, pool = setting
    short = replace(experiment, scenario=replace(experiment.scenario, max_steps=60))
    candidate = roster(short, "squad", 7, scale=0.1)
    weights = []
    for matches in both(short, candidate, [Trial(7, "fixed/tactical")], pool, training=True):
        batch = [t for m in matches for key, t in m.trajectories.items() if key[0] == "tank"]
        head = roster(short, "squad", 7, scale=0.1).model.types["tank"].execution
        update(head, batch[0].version, batch, learning_rate=0.003, epochs=5, gamma=0.9, clip=0.2)
        weights.append(torch.cat([p.detach().ravel() for p in head.parameters()]))
    torch.testing.assert_close(weights[0], weights[1], atol=1e-5, rtol=0)


def test_unsupported_policies_are_rejected(setting):
    experiment, _ = setting
    scenario = replace(experiment.scenario, native=True)
    pool = {"fixed/random": lambda kind, uid: RandomAttackPolicy()}
    with pytest.raises(ValueError, match="cannot play RandomAttackPolicy"):
        collect(scenario, roster(experiment, "squad", 1), "train", [Trial(1, "fixed/random")],
                pool, 1)
