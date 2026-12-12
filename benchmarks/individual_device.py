"""Disposable CPU/CUDA audit of real Stage 12 collection, PPO and batched inference.

No production run, checkpoint, gameplay setting or source module is modified.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import zipfile
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import distributions
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from gmcs.erl.opponents import Stream, fixed_pool, training_pool  # noqa: E402
from gmcs.erl.population import Candidate  # noqa: E402
from gmcs.erl.ppo import update  # noqa: E402
from gmcs.individual.experiment import load  # noqa: E402
from gmcs.individual.matches import play, references  # noqa: E402
from gmcs.individual.opponents import rule_mix_v1  # noqa: E402
from gmcs.individual.training import initial  # noqa: E402


def sync():
    torch.cuda.synchronize()


def memory():
    return {
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fingerprints(model):
    return {
        f"{kind}/{name}": head.fingerprint()
        for kind, unit in model.types.items()
        for name, head in unit.named_children()
    }


def ppo_once(source, batches, settings, device):
    """Include model copies/transfers, existing PPO checks, and finite validation."""
    torch.cuda.reset_peak_memory_stats()
    sync()
    started = perf_counter()
    model = deepcopy(source).to(device)
    sync()
    transferred = perf_counter()
    losses = {}
    for (kind, name), batch in sorted(batches.items()):
        losses[f"{kind}/{name}"] = update(
            getattr(model.types[kind], name),
            f"init-0/{kind}/{name}",
            batch,
            learning_rate=settings.learning_rate,
            epochs=settings.epochs,
            gamma=settings.gamma,
            clip=settings.clip,
        )
    sync()
    updated = perf_counter()
    model = model.to("cpu")
    sync()
    returned = perf_counter()
    valid = all(torch.isfinite(parameter).all().item() for parameter in model.parameters())
    if not valid:
        raise ValueError("Nonfinite disposable PPO weights")
    finished = perf_counter()
    return model, {
        "end_to_end_seconds": finished - started,
        "copy_and_transfer_seconds": transferred - started,
        "ppo_seconds_including_internal_validation": updated - transferred,
        "return_to_cpu_seconds": returned - updated,
        "finite_validation_seconds": finished - returned,
        "losses": losses,
        **memory(),
    }


def forward_audit(source_head, repeats):
    """Measure existing checked forward, with CPU I/O and resident tensor cases."""
    results = []
    for size in (1, 8, 64, 512, 4096):
        generator = torch.Generator(device="cpu").manual_seed(42)
        features = torch.randn(size, source_head.encoder.in_features, generator=generator)
        mask = torch.ones(size, source_head.actor.out_features, dtype=torch.bool)
        baseline = None
        for device in ("cpu", "cuda"):
            head = deepcopy(source_head).to(device)
            resident_features, resident_mask = features.to(device), mask.to(device)
            for mode in ("cpu_io", "resident"):

                def call(
                    head=head, resident_features=resident_features, resident_mask=resident_mask
                ):
                    x, m = (
                        (features.to(device), mask.to(device))
                        if mode == "cpu_io"
                        else (resident_features, resident_mask)
                    )
                    logits, values = head(x, m)
                    return (logits.cpu(), values.cpu()) if mode == "cpu_io" else (logits, values)

                with torch.no_grad():
                    call()
                    sync()
                    times = []
                    for _ in range(repeats):
                        sync()
                        started = perf_counter()
                        logits, values = call()
                        sync()
                        times.append(perf_counter() - started)
                    actual = (logits.cpu(), values.cpu())
                    if baseline is None:
                        baseline = actual
                    difference = max(
                        (a - b).abs().max().item() for a, b in zip(actual, baseline, strict=True)
                    )
                results.append(
                    {
                        "batch_size": size,
                        "device": device,
                        "mode": mode,
                        "median_seconds": median(times),
                        "seconds": times,
                        "max_abs_difference_from_cpu": difference,
                    }
                )
            del head, resident_features, resident_mask
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/device-audit")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("At least two measured repetitions are required")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Output must be empty; existing runs are never reused")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this comparison")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    (output / "individual_device.py").write_bytes(Path(__file__).read_bytes())
    experiment = load(ROOT / "configs/individual_pilot.yaml")
    settings = replace(experiment.settings, seed=42, device="cpu", workers=1)
    scenario = experiment.scenario
    state = scenario.initial(42)
    if (
        state.terrain.size != 32
        or scenario.max_steps != 120
        or tuple(scenario.composition.values()) != (4, 2, 2)
    ):
        raise ValueError("Audit requires 32x32, 4/2/2 and 120 ticks")
    population = initial(settings, experiment.architecture).population
    candidate = population[0]
    original = fingerprints(candidate.model)
    pool = training_pool(fixed_pool(references()), population, (), bind=lambda model: model.agent)
    trials = rule_mix_v1(settings, pool, Stream.ROLLOUT, 1, 4)
    rule_trial = next(trial for trial in trials if trial.opponent == "fixed/rule")
    for name, path in experiment.inputs.items():
        (output / name).write_bytes(path.read_bytes())
    with zipfile.ZipFile(output / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / "src/gmcs").rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, path.relative_to(ROOT))
        archive.write(ROOT / "pyproject.toml", "pyproject.toml")
    write(
        output / "plan.json",
        {
            "version": 1,
            "seed": 42,
            "config": "configs/individual_pilot.yaml",
            "settings": asdict(settings),
            "architecture": asdict(experiment.architecture),
            "trials": [asdict(t) for t in trials],
            "paired_device_trial": asdict(rule_trial),
            "repetitions": args.repeats,
            "warmups": 1,
            "torch_threads": 1,
            "torch_interop_threads": 1,
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "python": sys.version,
            "platform": platform.platform(),
            "dependencies": sorted((d.metadata["Name"], d.version) for d in distributions()),
            "git_revision": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
            ).stdout.strip(),
            "git_status": subprocess.run(
                ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True
            ).stdout,
            "inputs_sha256": {
                name: sha256(path.read_bytes()).hexdigest()
                for name, path in experiment.inputs.items()
            },
            "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "limitations": [
                "One initialization and one seat-paired device trial.",
                "PPO timings include existing validation and Adam creation.",
                "Forward microbenchmarks do not model game observation construction.",
                "Only temporary model copies are updated; no trained weights saved.",
            ],
        },
    )
    # Initialize CUDA before collection timing, without changing source weights.
    warm = deepcopy(candidate.model.types["tank"].execution).to("cuda")
    with torch.no_grad():
        warm(
            torch.zeros(1, warm.encoder.in_features, device="cuda"),
            torch.ones(1, warm.actor.out_features, device="cuda", dtype=torch.bool),
        )
    sync()
    del warm
    started = perf_counter()
    results = {"collection": [], "ppo": {}, "forward": []}
    batches = defaultdict(list)
    comparisons = {}
    for device in ("cpu", "cuda"):
        actor = (
            candidate
            if device == "cpu"
            else Candidate("init-0", deepcopy(candidate.model).to(device))
        )
        selected = trials if device == "cpu" else (rule_trial,)
        for trial in selected:
            for side in (0, 1):
                torch.cuda.reset_peak_memory_stats()
                sync()
                tick_started = perf_counter()
                match = play(
                    scenario, actor, "train", trial, pool[trial.opponent], side, training=True
                )
                sync()
                duration = perf_counter() - tick_started
                row = {
                    "device": device,
                    "trial": asdict(trial),
                    "side": side,
                    "seconds": duration,
                    "score": match.score,
                    "actions": match.actions,
                    "reward_ticks": sum(r != 0 for r in match.rewards),
                    "steps": len(match.rewards),
                    "rewards": match.rewards,
                    "map_sha256": match.layout,
                    **memory(),
                }
                if trial == rule_trial:
                    if device == "cpu":
                        comparisons[side] = row
                    else:
                        row["same_score_as_cpu"] = row["score"] == comparisons[side]["score"]
                        row["same_actions_as_cpu"] = row["actions"] == comparisons[side]["actions"]
                        row["same_rewards_as_cpu"] = row["rewards"] == comparisons[side]["rewards"]
                if device == "cpu":
                    for (kind, name, _), trajectory in match.trajectories.items():
                        batches[kind, name].append(trajectory)
                results["collection"].append(row)
                write(output / "results.json", results)
                print(
                    f"Collection {device} {trial.opponent}, seat {side}: {duration:.3f}s; "
                    f"score {match.score:.5f}; actions {match.actions}",
                    flush=True,
                )
        del actor
    results["batch"] = {
        f"{kind}/{name}": {"trajectories": len(batch), "samples": sum(len(t.steps) for t in batch)}
        for (kind, name), batch in sorted(batches.items())
    }
    if len(batches) != 6:
        raise ValueError("Expected fresh trajectories for all six heads")
    baseline = None
    for device in ("cpu", "cuda"):
        warmup, _ = ppo_once(candidate.model, batches, settings, device)
        del warmup
        measurements = []
        for _ in range(args.repeats):
            updated, timing = ppo_once(candidate.model, batches, settings, device)
            if baseline is None:
                baseline = {
                    name: value.detach().clone() for name, value in updated.state_dict().items()
                }
            timing["max_abs_weight_difference_from_cpu"] = max(
                (value - baseline[name]).abs().max().item()
                for name, value in updated.state_dict().items()
            )
            measurements.append(timing)
            del updated
        results["ppo"][device] = {
            "measurements": measurements,
            "median_end_to_end_seconds": median(t["end_to_end_seconds"] for t in measurements),
            "median_ppo_seconds": median(
                t["ppo_seconds_including_internal_validation"] for t in measurements
            ),
        }
        write(output / "results.json", results)
        print(
            f"PPO {device}: median end-to-end "
            f"{results['ppo'][device]['median_end_to_end_seconds']:.4f}s",
            flush=True,
        )
    results["forward"] = forward_audit(candidate.model.types["tank"].execution, 20)
    results["source_weights_unchanged"] = original == fingerprints(candidate.model)
    if not results["source_weights_unchanged"]:
        raise ValueError("Source model changed unexpectedly")
    results["wall_seconds_excluding_imports_and_setup"] = perf_counter() - started
    results["complete"] = True
    write(output / "results.json", results)
    print(f"Audit complete in {perf_counter() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
