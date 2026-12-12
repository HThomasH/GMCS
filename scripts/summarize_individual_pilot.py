"""Validate and summarize the completed three-seed individual ERL pilot.

Only JSON is read; checkpoint presence is checked without loading PyTorch.
No metrics are opened until all fifteen final checkpoints and reports exist.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

SEEDS = (42, 43, 44)
GENERATIONS = range(1, 6)
REFERENCES = {"fixed/random", "fixed/rule", "fixed/stationary"}
STREAMS = {"rollout": 3, "fitness": 4, "validation": 5, "test": 6}
TRAINING_HASH = "53c0b282e592b60d2b5284c4ba2252806c69e443d9760f07d9bfcd153ace37e3"
POSITIVE_TOLERANCE = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read {path}: {error}") from error


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def trials_check(trials, split, generation):
    expected = 4 if split in ("rollout", "fitness") else (6 if split == "validation" else 12)
    require(
        isinstance(trials, list) and len(trials) == expected,
        f"{split}: expected {expected} seat-paired trials",
    )
    seeds = []
    for trial in trials:
        seed = trial["seed"]
        require(
            type(seed) is int and 0 <= seed < 2**64 and seed >> 61 == STREAMS[split],
            f"{split}: wrong seed stream",
        )
        require(isinstance(trial["opponent"], str), f"{split}: invalid opponent")
        seeds.append(seed)
    require(len(set(seeds)) == len(seeds), f"{split}: duplicate trial seeds")
    opponents = Counter(trial["opponent"] for trial in trials)
    families = Counter(trial["opponent"].split("/", 1)[0] for trial in trials)
    if split in ("rollout", "fitness"):
        wanted = (
            Counter(fixed=2, current=2)
            if generation == 1
            else Counter(fixed=2, current=1, history=1)
        )
        require(
            families == wanted and opponents["fixed/rule"] == 2,
            f"{split}: expected two fixed/rule, current/history quotas",
        )
        require(
            all("/" in trial["opponent"] for trial in trials),
            f"{split}: malformed opponent version",
        )
    else:
        require(
            set(opponents) == REFERENCES and len(set(opponents.values())) == 1,
            f"{split}: unbalanced held-out opponents",
        )
    return set(seeds)


def metric_check(metric, trials, label):
    """Check paired score cardinality and recompute all opponent means."""
    pairs = len(trials)
    require(metric["episodes"] == 2 * pairs, f"{label}: episodes are not two per trial")
    scores = metric["scores"]
    require(
        isinstance(scores, list)
        and len(scores) == 2 * pairs
        and all(number(score) and -1 <= score <= 1 for score in scores),
        f"{label}: expected two finite normalized scores per trial",
    )
    require(
        number(metric["mean"]) and math.isclose(metric["mean"], fmean(scores), abs_tol=1e-12),
        f"{label}: inconsistent score mean",
    )
    steps = metric["steps"]
    require(type(steps) is int and 0 < steps <= 120 * 2 * pairs, f"{label}: invalid step budget")
    rewarded = metric["nonzero_rewards"]
    require(type(rewarded) is int and 0 <= rewarded <= steps, f"{label}: invalid reward tick count")
    maps = metric["maps"]
    require(
        isinstance(maps, list) and len(maps) == pairs, f"{label}: expected one map per paired trial"
    )
    for layout in maps:
        digest = layout["sha256"]
        require(
            isinstance(digest, str)
            and len(digest) == 64
            and all(char in "0123456789abcdef" for char in digest),
            f"{label}: malformed map digest",
        )
    by_opponent = defaultdict(list)
    for index, trial in enumerate(trials):
        by_opponent[trial["opponent"]].extend(scores[2 * index : 2 * index + 2])
    require(
        set(metric["by_opponent"]) == set(by_opponent),
        f"{label}: opponent summaries do not match trials",
    )
    for name, values in by_opponent.items():
        require(
            number(metric["by_opponent"][name])
            and math.isclose(metric["by_opponent"][name], fmean(values), abs_tol=1e-12),
            f"{label}: inconsistent opponent mean for {name}",
        )
    return {layout["sha256"] for layout in maps}


def summarize(output: Path):
    """Return validated summaries without writing to or modifying any run."""
    roots = {seed: output / f"seed-{seed}" / "run" for seed in SEEDS}
    # Preflight the entire campaign before opening a single score file. A JSON
    # report without its checkpoint is uncommitted and must never be interpreted.
    missing = []
    for root in roots.values():
        for name in (
            "manifest.json",
            "generation-0.pt",
            *(f"generation-{g}.{suffix}" for g in GENERATIONS for suffix in ("json", "pt")),
        ):
            path = root / name
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(str(path))
    require(not missing, "Pilot incomplete; no scores read. Missing/empty: " + ", ".join(missing))
    result, csv_rows = [], []
    all_maps = defaultdict(set)
    for seed, root in roots.items():
        try:
            protocol = read(root / "manifest.json")["protocol"]
            settings = protocol["settings"]
            for name, expected in {
                "seed": seed,
                "generations": 5,
                "population_size": 4,
                "gradient_candidates": 1,
                "rollout_episodes": 4,
                "fitness_episodes": 4,
                "validation_episodes": 6,
                "test_episodes": 12,
                "epochs": 2,
                "elite_count": 1,
            }.items():
                require(settings[name] == expected, f"seed {seed}: wrong setting {name}")
            require(
                protocol["opponent_schedule"] == "rule_mix_v1",
                f"seed {seed}: wrong opponent_schedule",
            )
            require(protocol["max_steps"] == 120, f"seed {seed}: expected 120 ticks")
            training_hash = protocol["training_map"]["sha256"]
            require(training_hash == TRAINING_HASH, "Expected approved Les Trois Passes map hash")
            maps = defaultdict(set)
            maps["train"].add(training_hash)
            validation_signature = None
            seen_training_seeds = set()
            generations, episodes, steps, seconds = [], 0, 0, 0.0
            rewarded_ticks, rollout_ticks, ppo_wins = 0, 0, []
            for generation in GENERATIONS:
                report = read(root / f"generation-{generation}.json")
                require(report["generation"] == generation, "Wrong generation identifier")
                wanted_splits = {"rollout", "fitness", "validation"}
                if generation == 5:
                    wanted_splits.add("test")
                require(
                    set(report["trials"]) == wanted_splits,
                    "Test must appear only in generation five",
                )
                require(("test" in report) == (generation == 5), "Unexpected/missing test results")
                split_seeds = {}
                for split, trials in report["trials"].items():
                    split_seeds[split] = trials_check(trials, split, generation)
                for first in split_seeds:
                    for second in split_seeds:
                        if first < second:
                            require(
                                not split_seeds[first] & split_seeds[second], "Seed streams overlap"
                            )
                for split in ("rollout", "fitness"):
                    require(
                        not seen_training_seeds & split_seeds[split],
                        "Training trial seeds reused across generations",
                    )
                    seen_training_seeds.update(split_seeds[split])
                    phase_seed = report["seeds"][split]
                    require(
                        type(phase_seed) is int and phase_seed >> 61 == STREAMS[split],
                        "Wrong phase seed stream",
                    )
                updates = report["updates"]
                require(len(updates) == 1, "Expected one PPO candidate update")
                fitness = report["fitness"]
                require(
                    len(fitness) == 4 and report["champion"] in fitness,
                    "Expected four evaluated candidates including champion",
                )
                measurements = []
                for update in updates:
                    maps["train"].update(metric_check(update, report["trials"]["rollout"], "PPO"))
                    rewarded_ticks += update["nonzero_rewards"]
                    rollout_ticks += update["steps"]
                    require(
                        update["version"].startswith(f"ppo-{generation}-"),
                        "Unexpected PPO update version",
                    )
                    require(update["version"] in fitness, "PPO candidate absent from fitness")
                    measurements.append(update)
                for candidate, metric in fitness.items():
                    maps["train"].update(
                        metric_check(metric, report["trials"]["fitness"], candidate)
                    )
                    measurements.append(metric)
                champion_score = fitness[report["champion"]]["mean"]
                require(
                    champion_score == max(metric["mean"] for metric in fitness.values()),
                    "Champion does not maximize training fitness",
                )
                if report["champion"] == updates[0]["version"]:
                    ppo_wins.append(generation)
                validation = report["validation"]
                maps["validation"].update(
                    metric_check(validation, report["trials"]["validation"], "validation")
                )
                signature = (report["trials"]["validation"], validation["maps"])
                if validation_signature is None:
                    validation_signature = signature
                require(
                    signature == validation_signature,
                    "Validation trials or maps changed between generations",
                )
                measurements.append(validation)
                if generation == 5:
                    maps["test"].update(
                        metric_check(report["test"], report["trials"]["test"], "test")
                    )
                    measurements.append(report["test"])
                expected_episodes = 76 if generation == 5 else 52
                require(
                    report["budget"]["episodes"]
                    == expected_episodes
                    == sum(metric["episodes"] for metric in measurements),
                    "Wrong generation match budget",
                )
                require(
                    report["budget"]["steps"] == sum(m["steps"] for m in measurements),
                    "Inconsistent generation step budget",
                )
                require(
                    report["budget"]["optimizer_steps"]
                    == sum(update["optimizer_steps"] for update in updates)
                    == 12,
                    "Wrong optimizer budget",
                )
                require(number(report["seconds"]) and report["seconds"] >= 0, "Invalid timing")
                seconds += report["seconds"]
                require(
                    number(report["elapsed"])
                    and math.isclose(report["elapsed"], seconds, rel_tol=1e-9, abs_tol=1e-6),
                    "Invalid elapsed time",
                )
                episodes += expected_episodes
                steps += report["budget"]["steps"]
                generations.append(
                    {
                        "generation": generation,
                        "mean": validation["mean"],
                        "by_opponent": {
                            name: validation["by_opponent"][name] for name in sorted(REFERENCES)
                        },
                        "champion": report["champion"],
                        "seconds": report["seconds"],
                    }
                )
                for opponent, score in {
                    "all": validation["mean"],
                    **{name: validation["by_opponent"][name] for name in sorted(REFERENCES)},
                }.items():
                    csv_rows.append(
                        {
                            "seed": seed,
                            "generation": generation,
                            "split": "validation",
                            "opponent": opponent,
                            "mean": score,
                        }
                    )
            require(episodes == 284, "Expected 284 matches per seed")
            require(
                maps["train"] == {training_hash}, "Training maps differ from fixed training map"
            )
            for first, second in (
                ("train", "validation"),
                ("train", "test"),
                ("validation", "test"),
            ):
                require(not maps[first] & maps[second], f"{first}/{second} maps overlap")
            for split, hashes in maps.items():
                all_maps[split].update(hashes)
            test = report["test"]
            for opponent, score in {
                "all": test["mean"],
                **{name: test["by_opponent"][name] for name in sorted(REFERENCES)},
            }.items():
                csv_rows.append(
                    {
                        "seed": seed,
                        "generation": 5,
                        "split": "test",
                        "opponent": opponent,
                        "mean": score,
                    }
                )
            result.append(
                {
                    "seed": seed,
                    "validation": generations,
                    "g5_minus_g1": generations[-1]["mean"] - generations[0]["mean"],
                    "g5_minus_g1_by_opponent": {
                        name: generations[-1]["by_opponent"][name]
                        - generations[0]["by_opponent"][name]
                        for name in sorted(REFERENCES)
                    },
                    "test_g5": {
                        "mean": test["mean"],
                        "by_opponent": {
                            name: test["by_opponent"][name] for name in sorted(REFERENCES)
                        },
                    },
                    "ppo_rewarded_ticks": rewarded_ticks,
                    "ppo_total_ticks": rollout_ticks,
                    "ppo_reward_fraction": rewarded_ticks / rollout_ticks,
                    "ppo_champion_generations": ppo_wins,
                    "new_ppo_champion_wins": len(ppo_wins),
                    "optimizer_steps": 12 * len(generations),
                    "episodes": episodes,
                    "steps": steps,
                    "compute_seconds_sum": seconds,
                }
            )
        except (KeyError, TypeError, IndexError, ZeroDivisionError) as error:
            raise ValueError(f"Malformed pilot data for seed {seed}: {error}") from error
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        require(
            not all_maps[first] & all_maps[second], "Cross-seed train/validation/test map overlap"
        )
    require(all_maps["train"] == {TRAINING_HASH}, "Expected one global training map hash")
    delta = fmean(item["g5_minus_g1"] for item in result)
    positives = sum(item["g5_minus_g1"] > POSITIVE_TOLERANCE for item in result)
    aggregate = {}
    for label, metrics in (
        ("validation_g1", [item["validation"][0] for item in result]),
        ("validation_g5", [item["validation"][-1] for item in result]),
        ("test_g5", [item["test_g5"] for item in result]),
    ):
        aggregate[label] = {
            "mean": fmean(metric["mean"] for metric in metrics),
            "by_opponent": {
                name: fmean(metric["by_opponent"][name] for metric in metrics)
                for name in sorted(REFERENCES)
            },
        }
    total_rewarded = sum(item["ppo_rewarded_ticks"] for item in result)
    total_ticks = sum(item["ppo_total_ticks"] for item in result)
    summary = {
        "version": 1,
        "seeds": result,
        "episodes": sum(s["episodes"] for s in result),
        "steps": sum(s["steps"] for s in result),
        "compute_seconds_sum": sum(s["compute_seconds_sum"] for s in result),
        "campaign_wall_seconds": None,
        "timing_definition": "Sum of generation runtimes across seeds; campaign wall time is "
        "unavailable in generation reports and is not inferred.",
        "aggregate": aggregate,
        "ppo_rewarded_ticks": total_rewarded,
        "ppo_total_ticks": total_ticks,
        "ppo_reward_fraction": total_rewarded / total_ticks,
        "optimizer_steps": sum(item["optimizer_steps"] for item in result),
        "new_ppo_champion_wins": sum(item["new_ppo_champion_wins"] for item in result),
        "mean_g5_minus_g1": delta,
        "positive_seeds": positives,
        "exploratory_progress": delta > POSITIVE_TOLERANCE and positives >= 2,
        "positive_tolerance": POSITIVE_TOLERANCE,
        "criterion": "mean G5-G1 > 1e-12 and at least two of three seeds > 1e-12",
        "limitations": [
            "Exploratory criterion, not statistical significance.",
            "Checkpoint existence checked; binary contents are not loaded.",
            "Two seats verified by score cardinality and collector ordering; "
            "reports do not contain independent seat identifiers.",
        ],
    }
    require(summary["episodes"] == 852, "Expected 852 campaign matches")
    return summary, csv_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/erl-pilot"))
    parser.add_argument(
        "--stdout", action="store_true", help="Print JSON without writing summaries"
    )
    args = parser.parse_args(argv)
    try:
        summary, rows = summarize(args.output)
    except ValueError as error:
        parser.exit(1, f"Pilot validation failed: {error}\n")
    if args.stdout:
        print(json.dumps(summary, indent=2, allow_nan=False))
        return
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (args.output / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("seed", "generation", "split", "opponent", "mean")
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Validated {summary['episodes']} matches; wrote summary.json and results.csv")


if __name__ == "__main__":
    main()
