"""Fixtures for conditional critic-initialization sensitivity; no learning runs."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
SPEC = spec_from_file_location(
    "critic_initialization",
    Path(__file__).resolve().parents[1] / "scripts/critic_initialization.py",
)
module = module_from_spec(SPEC)
SPEC.loader.exec_module(module)


@pytest.fixture
def samples(tmp_path):
    arrays = {}
    for head in module.HEADS:
        hidden = np.array([[0.5, -0.5], [0.25, 0.75], [-0.5, 0.25]], dtype=np.float32)
        weight = np.array([[0.2, -0.1]], dtype=np.float32)
        arrays.update(
            {
                f"{head}_hidden": hidden,
                f"{head}_critic_weight": weight,
                f"{head}_targets": np.array([0.1, 0.0, -0.2], dtype=np.float32),
                f"{head}_rollout_values": (hidden @ weight.T)[:, 0],
            }
        )
    path = tmp_path / "batch.npz"
    np.savez(path, **arrays)
    return path, arrays


def test_xavier_is_for_independent_one_row_layers():
    weights = module.alternative_weights(24, 100000, 42)
    assert weights.shape == (100000, 24)
    assert torch.equal(weights, module.alternative_weights(24, 100000, 42))
    assert weights.abs().max().item() <= np.sqrt(6 / 25)
    assert weights.var().item() == pytest.approx(2 / 25, rel=0.005)


def test_real_critic_zero_and_analytic_expectation(samples):
    path, arrays = samples
    before = path.read_bytes()
    data = module.load_samples(path)
    result = module.diagnose(data, count=128, repeats=1, cuda=False)
    assert sorted(result) == sorted(module.HEADS)
    row = result["tank_goal"]
    targets = arrays["tank_goal_targets"].astype(np.float64)
    hidden = arrays["tank_goal_hidden"].astype(np.float64)
    real = arrays["tank_goal_rollout_values"].astype(np.float64)
    assert row["mse_zero"] == pytest.approx(np.mean(targets**2))
    assert row["mse_real_critic"] == pytest.approx(np.mean((real - targets) ** 2))
    assert row["analytic_expected_mse"] == pytest.approx(
        np.mean(targets**2) + 2 / 3 * np.mean(np.sum(hidden**2, axis=1))
    )
    assert 0 <= row["devices"]["cpu"]["statistics"]["percent_better_than_zero"] <= 100
    assert path.read_bytes() == before


def test_batch_mse_matches_individual_predictions():
    hidden = torch.tensor([[0.1, 0.3], [0.5, -0.2]])
    targets = torch.tensor([0.2, 0.1])
    weights = module.alternative_weights(2, 32, 99)
    errors, stats, duration = module.evaluate(hidden, targets, weights, "cpu")
    expected = torch.stack([((hidden @ weight - targets) ** 2).mean() for weight in weights])
    torch.testing.assert_close(errors, expected)
    assert stats["median_mse"] == pytest.approx(np.median(expected.numpy()))
    assert duration > 0


def test_zero_hidden_has_no_sensitivity():
    hidden, targets = torch.zeros(4, 3), torch.tensor([0.1, 0.2, 0.3, 0.4])
    errors, stats, _ = module.evaluate(hidden, targets, module.alternative_weights(3, 16, 0), "cpu")
    torch.testing.assert_close(errors, torch.full((16,), targets.square().mean()))
    assert stats["percent_better_than_zero"] == 0


@pytest.mark.parametrize("problem", ["missing", "shape", "nan", "mismatch", "not_tanh"])
def test_rejects_bad_sample_inputs(samples, problem):
    path, arrays = samples
    if problem == "missing":
        del arrays["tank_goal_hidden"]
    elif problem == "shape":
        arrays["tank_goal_targets"] = np.zeros(2, dtype=np.float32)
    elif problem == "nan":
        arrays["tank_goal_targets"][0] = np.nan
    elif problem == "mismatch":
        arrays["tank_goal_rollout_values"] += 1
    else:
        arrays["tank_goal_hidden"][0, 0] = 2
    np.savez(path, **arrays)
    with pytest.raises(ValueError):
        module.load_samples(path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cpu_cuda_share_weights_and_agree():
    hidden = torch.tensor([[0.1, 0.3], [0.5, -0.2]])
    targets = torch.tensor([0.2, 0.1])
    weights = module.alternative_weights(2, 64, 42)
    cpu, _, _ = module.evaluate(hidden, targets, weights, "cpu")
    cuda, _, _ = module.evaluate(hidden, targets, weights, "cuda")
    torch.testing.assert_close(cpu, cuda, rtol=2e-5, atol=2e-6)
