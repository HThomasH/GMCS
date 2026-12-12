"""Conditional last-layer critic initialization sensitivity on one fixed real batch.

No actor, hidden activation, target, trajectory or saved model is changed. The
alternative weights are diagnostic samples, never selected or used for training.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

HEADS = tuple(
    f"{kind}_{head}" for kind in ("tank", "ship", "drone") for head in ("goal", "execution")
)
SUFFIXES = ("hidden", "critic_weight", "targets", "rollout_values")


def load_samples(path):
    samples = {}
    with np.load(path, allow_pickle=False) as archive:
        missing = [
            f"{name}_{suffix}"
            for name in HEADS
            for suffix in SUFFIXES
            if f"{name}_{suffix}" not in archive
        ]
        if missing:
            raise ValueError("Missing NPZ keys: " + ", ".join(missing))
        for name in HEADS:
            data = {suffix: np.array(archive[f"{name}_{suffix}"], copy=True) for suffix in SUFFIXES}
            hidden = data["hidden"]
            if hidden.ndim != 2 or not all(hidden.shape):
                raise ValueError(f"{name}: hidden must have nonempty shape [N,H]")
            count, width = hidden.shape
            expected = {
                "critic_weight": (1, width),
                "targets": (count,),
                "rollout_values": (count,),
            }
            for suffix, array in data.items():
                if array.dtype.kind != "f" or not np.isfinite(array).all():
                    raise ValueError(f"{name}/{suffix}: expected finite floating values")
                if suffix in expected and array.shape != expected[suffix]:
                    raise ValueError(f"{name}/{suffix}: expected shape {expected[suffix]}")
            if np.abs(hidden).max() > 1 + 1e-6:
                raise ValueError(f"{name}: hidden activations must be tanh outputs")
            actual = (hidden.astype(np.float64) @ data["critic_weight"].astype(np.float64).T)[:, 0]
            if not np.allclose(actual, data["rollout_values"], rtol=2e-5, atol=2e-6):
                raise ValueError(
                    f"{name}: hidden/weight does not reproduce rollout values at zero bias"
                )
            samples[name] = data
    return samples


def alternative_weights(width, count, seed):
    """Independent Xavier draws for count layers of shape [1,H], not one [count,H] layer."""
    if width < 1 or count < 1:
        raise ValueError("width and count must be positive")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    bound = math.sqrt(6.0 / (width + 1))
    return torch.empty(count, width, dtype=torch.float32).uniform_(
        -bound, bound, generator=generator
    )


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def evaluate(hidden, targets, weights, device):
    """Time CPU input transfer, batched MSE, CPU return and CPU statistics together."""
    synchronize(device)
    started = perf_counter()
    with torch.no_grad():
        x, y, w = hidden.to(device), targets.to(device), weights.to(device)
        predictions = w @ x.T
        errors = (predictions - y.unsqueeze(0)).square().mean(dim=1).cpu()
    synchronize(device)
    values = errors.double().numpy()
    # Use the same float32 reduction as alternatives so an exact tie (for
    # example all-zero hidden activations) cannot count as beating zero.
    zero = targets.square().mean().item()
    stats = {
        "percent_better_than_zero": 100 * float(np.mean(values < zero)),
        "mean_mse": float(np.mean(values)),
        "median_mse": float(np.median(values)),
        "quantiles_mse": {
            str(q): float(np.quantile(values, q)) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
        },
    }
    return errors, stats, perf_counter() - started


def diagnose(data, count=4096, seed=42, repeats=3, cuda=True):
    if count < 1 or repeats < 1:
        raise ValueError("count and repeats must be positive")
    result = {}
    for name in sorted(data):
        arrays = data[name]
        hidden = torch.tensor(arrays["hidden"], dtype=torch.float32)
        targets = torch.tensor(arrays["targets"], dtype=torch.float32)
        # A labelled seed keeps each head independent of iteration order. Both
        # devices receive exactly the same CPU-generated weight matrix.
        head_seed = int.from_bytes(
            sha256(f"critic-init-v1/{seed}/{name}".encode()).digest()[:8], "little"
        )
        weights = alternative_weights(hidden.shape[1], count, head_seed)
        zero = float(np.mean(arrays["targets"].astype(np.float64) ** 2))
        real = float(
            np.mean(
                (arrays["rollout_values"].astype(np.float64) - arrays["targets"].astype(np.float64))
                ** 2
            )
        )
        expected = zero + 2 / (hidden.shape[1] + 1) * float(
            np.mean(np.sum(arrays["hidden"].astype(np.float64) ** 2, axis=1))
        )
        row = {
            "samples": hidden.shape[0],
            "hidden_width": hidden.shape[1],
            "head_seed": head_seed,
            "mse_zero": zero,
            "mse_real_critic": real,
            "real_minus_zero": real - zero,
            "real_beats_zero": real < zero,
            "real_to_zero_ratio": real / zero if zero else None,
            "analytic_expected_mse": expected,
            "weight_sha256": sha256(weights.numpy().tobytes()).hexdigest(),
            "devices": {},
        }
        reference = None
        for device in ("cpu", "cuda") if cuda and torch.cuda.is_available() else ("cpu",):
            evaluate(hidden, targets, weights, device)  # warmup, excluded
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(repeats):
                errors, stats, seconds = evaluate(hidden, targets, weights, device)
                times.append(seconds)
            measurements = {
                "statistics": stats,
                "seconds": times,
                "median_seconds_cpu_io_and_statistics": median(times),
            }
            if reference is None:
                reference = errors
            else:
                torch.testing.assert_close(errors, reference, rtol=2e-5, atol=2e-6)
                measurements["max_abs_mse_difference_from_cpu"] = (
                    (errors - reference).abs().max().item()
                )
                measurements["concordance_rtol"] = 2e-5
                measurements["concordance_atol"] = 2e-6
                measurements["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                measurements["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            row["devices"][device] = measurements
        if "cuda" in row["devices"]:
            row["cpu_over_cuda_time_ratio"] = (
                row["devices"]["cpu"]["median_seconds_cpu_io_and_statistics"]
                / row["devices"]["cuda"]["median_seconds_cpu_io_and_statistics"]
            )
        result[name] = row
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/ppo-audit/head-samples.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/critic-init"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**64:
        parser.error("seed must be an unsigned 64-bit integer")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output must be empty; existing diagnostics are never overwritten")
    torch.set_num_threads(1)
    data = load_samples(args.input)
    summary = {
        "version": 1,
        "seed": args.seed,
        "initializations_per_head": 4096,
        "repetitions": 3,
        "warmups": 1,
        "torch_threads": torch.get_num_threads(),
        "input": str(args.input.resolve()),
        "input_sha256": sha256(args.input.read_bytes()).hexdigest(),
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "python": sys.version,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "distribution": "Independent Xavier uniform last layers [1,H], "
        "bound sqrt(6/(H+1)), bias zero; CPU RNG shared by both devices",
        "timing": "One CPU thread; synchronized CUDA; includes input/weight transfer, "
        "batched prediction MSE, return to CPU, and summary statistics",
        "limitations": "Conditional on one frozen batch, hidden activations and targets. "
        "No weight selection, actor change or learning. "
        "Analytic expectation is over the last-layer weights only.",
        "heads": diagnose(data, seed=args.seed),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "critic_initialization.py").write_bytes(Path(__file__).read_bytes())
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name, row in summary["heads"].items():
        better_percent = row["devices"]["cpu"]["statistics"]["percent_better_than_zero"]
        print(
            f"{name}: actual {row['mse_real_critic']:.6g}, zero {row['mse_zero']:.6g}, "
            f"random expectation {row['analytic_expected_mse']:.6g}; "
            f"better-than-zero {better_percent:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
