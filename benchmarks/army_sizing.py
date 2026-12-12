"""Exploratory paired army-size benchmark; no training or gameplay changes.

Run from the repository root with its Python environment. All results, including
incremental per-match traces, are written below --output (default runs/army-sizing).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing
import platform
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from importlib.metadata import distributions
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmcs.config import load_unit_setup  # noqa: E402
from gmcs.initialization import initialize_game  # noqa: E402
from gmcs.interactions import InteractionStatus  # noqa: E402
from gmcs.movement import MoveStatus  # noqa: E402
from gmcs.outcomes import determine_outcome  # noqa: E402
from gmcs.reference_policies import random_legal_policies, rule_based_policies  # noqa: E402
from gmcs.scoring import EpisodeScoring  # noqa: E402
from gmcs.session import GameSession  # noqa: E402
from gmcs.terrain import Terrain, TerrainMap  # noqa: E402
from gmcs.units import Lifecycle, UnitType  # noqa: E402
from gmcs.yaml_io import load_yaml  # noqa: E402

COMPOSITIONS = ((2, 1, 1), (3, 2, 1), (4, 2, 2), (5, 3, 2))
MATCHUPS = (("rule", "rule"), ("random", "random"), ("rule", "random"), ("random", "rule"))
HORIZONS = (40, 80, 120, 160)
PASSAGES = {"west": range(8, 11), "center": range(14, 18), "east": range(21, 24)}


def seed_for(seed: int, *labels: object) -> int:
    """Version-1 labelled derivation independent of plan order and unit IDs."""
    payload = json.dumps([1, seed, *labels], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def load_inputs(map_path: Path, units_path: Path):
    data = load_yaml(map_path)
    if not isinstance(data, dict) or set(data) != {"version", "start", "rows"}:
        raise ValueError("Map must contain exactly version, start and rows")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("Map version must be integer 1")
    if data["start"] != [25, 15] or not isinstance(data["rows"], list):
        raise ValueError("Expected approved start [25, 15] and a list of rows")
    terrain = TerrainMap.from_ascii(data["rows"], start=tuple(data["start"]))
    if terrain.size != 32:
        raise ValueError("Expected a 32 by 32 map")
    specs, _ = load_unit_setup(units_path)
    return terrain, specs


def bay_at(terrain, position):
    """Operational bay proxy: WATER in rows 10..21, west x4..7/east x24..27."""
    row, col = position
    if 10 <= row <= 21 and terrain.terrain_at(position) is Terrain.WATER:
        if 4 <= col <= 7:
            return "west"
        if 24 <= col <= 27:
            return "east"
    return None


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_match(job):
    started = perf_counter()
    terrain, specs = load_inputs(Path(job["map"]), Path(job["units"]))
    composition = dict(zip(UnitType, job["composition"], strict=True))
    state = initialize_game(terrain, specs, composition)
    initial_units = [asdict(unit) for unit in state.units]
    scoring = EpisodeScoring.from_initial_state(state)
    session = GameSession(state, seed=seed_for(job["seed"], "engine"), time_step=0.5, max_steps=160)
    bundles = {
        name: {kind: factory() for kind in UnitType}
        for name, factory in (("rule", rule_based_policies), ("random", random_legal_policies))
    }
    # Homogeneous seats use seat as actor identity. In mixed seats, policy is the
    # identity so swapping seats preserves its per-kind/per-ordinal streams.
    ordinals = Counter()
    rngs = {}
    for unit in state.units:
        actor = (
            job["policies"][unit.team_id]
            if len(set(job["policies"])) == 2
            else f"{job['policies'][unit.team_id]}-seat-{unit.team_id}"
        )
        key = unit.team_id, unit.unit_type
        ordinal = ordinals[key]
        ordinals[key] += 1
        rngs[unit.unit_id] = np.random.Generator(
            np.random.PCG64(seed_for(job["seed"], "actor", actor, str(unit.unit_type), ordinal))
        )
    identity = {unit.unit_id: (unit.team_id, str(unit.unit_type)) for unit in state.units}
    counts = defaultdict(Counter)
    first_death = {}
    pass_visitors = defaultdict(set)
    bay_visitors = defaultdict(set)
    traces, snapshots = [], []
    previous_scores = scoring.scores(state)
    reward_ticks = Counter()

    def observe():
        for unit in state.units:
            if unit.lifecycle is not Lifecycle.ACTIVE:
                continue
            row, col = unit.position
            if unit.unit_type is UnitType.TANK and row in (15, 16):
                for name, columns in PASSAGES.items():
                    if col in columns:
                        pass_visitors[unit.team_id, name].add(unit.unit_id)
            if unit.unit_type is UnitType.SHIP:
                bay = bay_at(terrain, unit.position)
                if bay:
                    bay_visitors[unit.team_id, bay].add(unit.unit_id)
                    counts[unit.team_id, "ship"][f"bay_{bay}_unit_ticks"] += 1

    observe()
    for horizon in HORIZONS:
        while session.tick < horizon and session.outcome is None:
            actions = {
                unit.unit_id: session.decide_unit_action(
                    unit.unit_id, bundles[job["policies"][unit.team_id]], rngs[unit.unit_id]
                )
                for unit in state.units
                if unit.lifecycle is Lifecycle.ACTIVE
            }
            result = session.step(actions)
            state, event = result.state, result.event
            for uid, action in event.actions.items():
                counts[identity[uid]][f"actions_{action.kind}"] += 1
                status = event.outcomes[uid]
                if status is InteractionStatus.HIT:
                    counts[identity[uid]]["hits"] += 1
                if isinstance(status, MoveStatus) and status is not MoveStatus.MOVED:
                    counts[identity[uid]]["movement_blocks"] += 1
                    counts[identity[uid]][f"movement_{status}"] += 1
            for uid in event.destroyed_unit_ids:
                counts[identity[uid]]["deaths"] += 1
                first_death.setdefault(identity[uid], event.tick)
            scores = scoring.scores(state)
            for team in scores:
                if scores[team] != previous_scores[team]:
                    reward_ticks[team] += 1
            previous_scores = scores
            observe()
            traces.append(
                {
                    "tick": event.tick,
                    "actions": {uid: asdict(action) for uid, action in actions.items()},
                    "outcomes": dict(event.outcomes),
                    "destroyed_unit_ids": event.destroyed_unit_ids,
                    "scores": scores,
                    "units": [asdict(unit) for unit in state.units],
                }
            )
        # Prefix time-limit outcome is evaluated on this exact prefix, never by
        # resimulating. Early terminal states are carried forward unchanged.
        outcome = session.outcome or determine_outcome(state, at_limit=True)
        scores = scoring.scores(state)
        for team in (0, 1):
            for kind in UnitType:
                row = {
                    "match_id": job["match_id"],
                    "seed": job["seed"],
                    "composition": "/".join(map(str, job["composition"])),
                    "policies": "/".join(job["policies"]),
                    "horizon": horizon,
                    "observed_tick": session.tick,
                    "team": team,
                    "policy": job["policies"][team],
                    "type": str(kind),
                    "score": scores[team],
                    "reason": str(outcome.reason),
                    "winner": outcome.winning_team_id,
                    "draw": outcome.is_draw,
                    "early_terminal": session.tick < horizon,
                    "first_destruction_tick": first_death.get((team, str(kind))),
                    "reward_nonzero_ticks": reward_ticks[team],
                    "compute_seconds": perf_counter() - started,
                }
                for metric in (
                    "deaths",
                    "hits",
                    "movement_blocks",
                    "actions_move",
                    "actions_attack",
                    "actions_idle",
                    "bay_west_unit_ticks",
                    "bay_east_unit_ticks",
                ):
                    row[metric] = counts[team, str(kind)][metric]
                for name in PASSAGES:
                    row[f"distinct_tanks_{name}"] = (
                        len(pass_visitors[team, name]) if kind is UnitType.TANK else 0
                    )
                for name in ("west", "east"):
                    row[f"distinct_ships_bay_{name}"] = (
                        len(bay_visitors[team, name]) if kind is UnitType.SHIP else 0
                    )
                snapshots.append(row)
    elapsed = perf_counter() - started
    result = {
        "plan": job,
        "compute_seconds": elapsed,
        "rows": snapshots,
        "movement_status_counts": {
            f"{team}/{kind}": dict(value) for (team, kind), value in counts.items()
        },
        "initial_units": initial_units,
        "ticks": traces,
        "terminal_units": [asdict(unit) for unit in state.units],
    }
    # Each worker owns a distinct file; completed matches survive interruption.
    write_json(Path(job["output"]) / f"match-{job['match_id']:03d}.json", result)
    return {"match_id": job["match_id"], "compute_seconds": elapsed, "rows": snapshots}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/army-sizing")
    args = parser.parse_args()
    if (
        args.workers < 1
        or len(set(args.seeds)) != len(args.seeds)
        or any(not 0 <= seed < 2**64 for seed in args.seeds)
    ):
        parser.error("workers must be positive; seeds must be unique unsigned 64-bit integers")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Output directory must be empty to avoid mixing campaigns")
    output.mkdir(parents=True, exist_ok=True)
    map_path, units_path = ROOT / "configs/les_trois_passes.yaml", ROOT / "configs/units.yaml"
    load_inputs(map_path, units_path)
    for path in (map_path, units_path):
        (output / path.name).write_bytes(path.read_bytes())
    (output / "army_sizing.py").write_bytes(Path(__file__).read_bytes())
    with zipfile.ZipFile(output / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / "src/gmcs").rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, path.relative_to(ROOT))
        archive.write(ROOT / "pyproject.toml", "pyproject.toml")
    jobs = [
        {
            "match_id": index,
            "composition": composition,
            "policies": policies,
            "seed": seed,
            "map": str(output / map_path.name),
            "units": str(output / units_path.name),
            "output": str(output),
        }
        for index, (composition, seed, policies) in enumerate(
            (composition, seed, policies)
            for composition in COMPOSITIONS
            for seed in args.seeds
            for policies in MATCHUPS
        )
    ]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout
    write_json(
        output / "plan.json",
        {
            "version": 1,
            "jobs": jobs,
            "horizons": HORIZONS,
            "time_step": 0.5,
            "training_budget": 0,
            "observation": "authorized unit reports",
            "communication": "none; autonomous reference bundles",
            "scenario": "fixed approved map; deterministic automatic deployment",
            "seed_derivation": (
                "SHA256 JSON [1, seed, labels...], first 8 bytes little endian; PCG64"
            ),
            "actor_identity": (
                "policy for mixed seats; policy+seat for homogeneous seats; kind+ordinal"
            ),
            "bay_definition": (
                "WATER cells rows 10..21, west columns 4..7, east columns 24..27; geometric proxy"
            ),
            "passage_definition": "active tank occupying row 15 or 16 in x8..10, x14..17, x21..23",
            "reward_definition": "team score delta; counted per team, repeated on type rows",
            "prefix_definition": (
                "same rollout at 40/80/120/160; early terminal state carried forward"
            ),
            "limitation": "exploratory fixed-map reference comparison, no learned-policy claim",
            "git_revision": revision,
            "git_status": dirty,
            "python": sys.version,
            "platform": platform.platform(),
            "workers": args.workers,
            "dependencies": sorted((d.metadata["Name"], d.version) for d in distributions()),
            "input_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (map_path, units_path)
            },
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
    started, completed, rows = perf_counter(), [], []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        futures = [executor.submit(run_match, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            completed.append({k: v for k, v in result.items() if k != "rows"})
            rows.extend(result["rows"])
            rows.sort(key=lambda row: (row["match_id"], row["horizon"], row["team"], row["type"]))
            with (output / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            write_json(
                output / "summary.json",
                {
                    "completed_matches": len(completed),
                    "planned_matches": len(jobs),
                    "wall_seconds": perf_counter() - started,
                    "matches": completed,
                    "rows": rows,
                },
            )
            print(
                f"Completed {len(completed)}/{len(jobs)}: match {result['match_id']} "
                f"in {result['compute_seconds']:.2f}s; wall {perf_counter() - started:.2f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
