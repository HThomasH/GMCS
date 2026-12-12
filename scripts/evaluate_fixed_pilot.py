"""Read-only, post-pilot fixed-map diagnostic; never used for policy selection."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch

from gmcs.erl.checkpoint import load_state
from gmcs.erl.collection import Trial
from gmcs.erl.opponents import Stream, derive, fixed_pool
from gmcs.individual.experiment import load
from gmcs.individual.matches import Scenario, collect, references
from gmcs.individual.policy import Roster
from gmcs.individual.training import summarize
from gmcs.provenance import environment
from gmcs.yaml_io import load_yaml

VERSION = "fixed-pilot-evaluation-v1"
MAP_SHA256 = "53c0b282e592b60d2b5284c4ba2252806c69e443d9760f07d9bfcd153ace37e3"
REFERENCE_ORDER = ("rule", "random", "stationary")


@dataclass(frozen=True)
class FixedEvaluationScenario(Scenario):
    """Keep the real held-out split labels while supplying the approved fixed map."""

    def terrain_for(self, seed, split):
        if split not in ("validation", "test") or self.training_map is None:
            raise ValueError("Fixed diagnostic accepts validation/test only")
        return self.training_map, None, sha256(self.training_map.cells.tobytes()).hexdigest()


def evaluation_seed(seed, split, index):
    if seed not in (42, 43, 44) or split not in ("validation", "test"):
        raise ValueError("Expected pilot seed 42, 43 or 44 and a held-out split")
    payload = json.dumps([VERSION, seed, split, index], separators=(",", ":")).encode()
    # Existing trial streams use high bits 3..6; reserve stream 7 for this diagnostic.
    return (7 << 61) | (int.from_bytes(sha256(payload).digest()[:8], "little") & ((1 << 61)-1))


def trial_plan(seed):
    return {
        split: tuple(Trial(evaluation_seed(seed, split, i), f"fixed/{REFERENCE_ORDER[i % 3]}")
                     for i in range(count))
        for split, count in (("validation", 6), ("test", 12))
    }


def original_trial_seeds(settings):
    """Reconstruct all pilot trial seeds without opening any original score files."""
    seeds = set()
    for generation in range(1, settings.generations + 1):
        for stream, count in ((Stream.ROLLOUT, settings.rollout_episodes),
                              (Stream.FITNESS, settings.fitness_episodes)):
            seeds.update(derive(settings.seed, stream, generation, i + 1) for i in range(count))
    for stream, count in ((Stream.VALIDATION, settings.validation_episodes),
                          (Stream.TEST, settings.test_episodes)):
        seeds.update(derive(settings.seed, stream, index=i + 1) for i in range(count))
    return seeds


def _file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def read_pilot(pilot, seed):
    directory = pilot / f"seed-{seed}" / "run"
    config = directory / "config.yaml"
    raw = load_yaml(config)
    for key, name in (("game_config", "game.yaml"), ("unit_config", "units.yaml"),
                      ("training_map", "training_map.yaml")):
        if (directory / raw[key]).resolve() != (directory / name).resolve():
            raise ValueError("Diagnostic must load the archived pilot inputs only")
    experiment = load(config)
    manifest_path = directory / "manifest.json"
    protocol = json.loads(manifest_path.read_text(encoding="utf-8"))["protocol"]
    hashes = {name: _file_hash(path) for name, path in experiment.inputs.items()}
    if hashes != protocol["inputs_sha256"]:
        raise ValueError("Archived pilot input fingerprint mismatch")
    architecture = {**asdict(experiment.architecture),
                    "train_types": list(experiment.architecture.train_types)}
    if (protocol["settings"] != asdict(experiment.settings)
            or protocol["architecture"] != architecture
            or protocol["task"] != "gmcs-individual-v2"
            or protocol["game_revision"] != 9 or protocol["max_steps"] != 120
            or protocol["opponent_schedule"] != experiment.opponent_schedule
            or experiment.opponent_schedule != "rule_mix_v1"):
        raise ValueError("Pilot protocol and archived configuration disagree")
    settings, scenario = experiment.settings, experiment.scenario
    if (settings.seed != seed or settings.generations != 5 or settings.population_size != 4
            or settings.rollout_episodes != 4 or settings.fitness_episodes != 4
            or settings.validation_episodes != 6 or settings.test_episodes != 12
            or scenario.max_steps != 120 or scenario.config.game.time_step != 0.5
            or {kind.value: count for kind, count in scenario.composition.items()}
            != {"tank": 4, "ship": 2, "drone": 2}):
        raise ValueError("Expected the approved five-generation 4/2/2 pilot")
    terrain = scenario.training_map
    digest = sha256(terrain.cells.tobytes()).hexdigest()
    if (digest != MAP_SHA256 or protocol["training_map"] != {
            "sha256": digest, "size": 32, "starts": [[25, 15], [5, 15]],
            "generation_seed": None}
            or terrain.size != 32 or terrain.starts != ((25, 15), (5, 15))):
        raise ValueError("Pilot must use the approved Les Trois Passes map")
    source = Path(__file__).resolve().parents[1] / "src" / "gmcs"
    package_hash = sha256()
    for path in sorted(source.rglob("*.py")):
        package_hash.update(path.relative_to(source).as_posix().encode())
        package_hash.update(path.read_bytes())
    if package_hash.hexdigest() != protocol["package_digest"]:
        raise ValueError("Evaluation source differs from the pilot implementation")
    states, checkpoint_hashes = {}, {}
    for generation in (1, 5):
        path = directory / f"generation-{generation}.pt"
        state = load_state(path, protocol, settings,
                           factory=lambda: Roster(experiment.architecture, 0, seed))
        if state.generation != generation:
            raise ValueError("Unexpected checkpoint generation")
        states[generation] = state
        checkpoint_hashes[path.name] = _file_hash(path)
    return experiment, protocol, states, {
        **hashes, "manifest.json": _file_hash(manifest_path), **checkpoint_hashes,
    }


def evaluate(pilot, output, seed):
    """Evaluate frozen G1/G5 on new trials and write only a new output directory."""
    pilot, output = Path(pilot).resolve(), Path(output).resolve()
    if seed not in (42, 43, 44):
        raise ValueError("Expected seed 42, 43 or 44")
    if output == pilot or output.is_relative_to(pilot) or pilot.is_relative_to(output):
        raise ValueError("Evaluation output must be separate from the pilot")
    destination = output / f"seed-{seed}"
    if destination.exists():
        raise FileExistsError(destination)
    torch.set_num_threads(1)
    start = perf_counter()
    experiment, protocol, states, inputs = read_pilot(pilot, seed)
    plans = trial_plan(seed)
    new_seeds = [trial.seed for trials in plans.values() for trial in trials]
    old_seeds = set().union(*(original_trial_seeds(replace(experiment.settings, seed=pilot_seed))
                             for pilot_seed in (42, 43, 44)))
    if len(set(new_seeds)) != 18 or set(new_seeds) & old_seeds:
        raise ValueError("Diagnostic trials overlap one another or the original pilot")
    scenario = FixedEvaluationScenario(**asdict_scenario(experiment.scenario))
    pool = fixed_pool(references())
    if sorted(pool) != protocol["references"]:
        raise ValueError("Reference suite differs from pilot")
    champions, metrics = {}, {}
    for generation, state in states.items():
        champion = state.population[0]
        before = champion.model.fingerprint()
        champion.model.eval()
        champion.model.requires_grad_(False)
        champions[str(generation)] = {"version": champion.version, "fingerprint": before,
                                       "selection": "checkpoint population[0]"}
        for split in (("validation",) if generation == 1 else ("validation", "test")):
            phase_start = perf_counter()
            with torch.no_grad():
                results = collect(scenario, champion, split, plans[split], pool, 1, training=False)
            if (champion.model.fingerprint() != before or any(m.trajectories for m in results)
                    or any(m.layout != MAP_SHA256 or m.map_seed is not None for m in results)):
                raise RuntimeError("Read-only fixed-map isolation check failed")
            metrics[f"generation-{generation}/{split}"] = {
                **summarize(results), "seconds": perf_counter() - phase_start,
                "matches": [{"opponent": match.opponent, "side": match.side,
                             "trial_seed": plans[split][i // 2].seed, "score": match.score,
                             "rewards": list(match.rewards), "ticks": len(match.rewards),
                             "reward_ticks": [tick for tick, reward in enumerate(match.rewards, 1)
                                              if reward != 0], "actions": match.actions}
                            for i, match in enumerate(results)],
            }
    result = {
        "version": VERSION, "seed": seed, "pilot": str(pilot),
        "interpretation": "post-pilot diagnostic only",
        "map_sha256": MAP_SHA256, "champions": champions, "metrics": metrics,
        "trials": {split: [asdict(trial) for trial in trials] for split, trials in plans.items()},
        "inputs_sha256": inputs, "script_sha256": _file_hash(Path(__file__)),
        "source_protocol": protocol,
        "environment": environment("torch"), "seconds": perf_counter() - start,
        "audit": {"original_scores_read": False, "weights_unchanged": True,
                  "training": False, "optimizer_steps": 0, "fixed_map_only": True,
                  "original_trial_count": len(old_seeds), "new_unique_trials": 18,
                  "trial_seed_overlap": [], "reserved_seed_stream": 7,
                  "validation_paired_across_generations": True,
                  "expected_matches": 48,
                  "matches": sum(value["episodes"] for value in metrics.values())},
    }
    if result["audit"]["matches"] != 48:
        raise RuntimeError("Expected exactly 48 matches")
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "evaluation.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
    )
    return result


def asdict_scenario(scenario):
    # dataclasses.asdict would copy the terrain's private storage unnecessarily.
    return {name: getattr(scenario, name) for name in Scenario.__dataclass_fields__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("runs/erl-pilot"))
    parser.add_argument("--output", type=Path, default=Path("runs/fixed-eval"))
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    args = parser.parse_args()
    evaluate(args.pilot, args.output, args.seed)


if __name__ == "__main__":
    main()
