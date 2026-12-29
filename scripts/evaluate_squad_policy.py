"""Compare the tactical and squad policies against the same opponents, from both seats.

Opponents are scripted policies or frozen networks of the tactical PPO profile. The
script never trains anything. It prints one line per game set and writes a JSON file.
"""

import argparse
import json
from functools import partial
from hashlib import sha256
from math import sqrt
from multiprocessing import Pool
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

from gmcs.contact_policy import ContactPursuitPolicy
from gmcs.individual.experiment import load, trained_opponent
from gmcs.initialization import initialize_game
from gmcs.provenance import environment
from gmcs.scoring import EpisodeScoring
from gmcs.session import GameSession
from gmcs.squad_policy import SquadPolicy
from gmcs.tactical_policy import TacticalPolicy
from gmcs.units import Lifecycle

CONFIG = Path(__file__).resolve().parents[1] / "configs/individual_rev11_tactical_ppo_long.yaml"
_NETWORKS = {}


def build(name, specs, networks, kind, uid):
    if name in networks:
        if name not in _NETWORKS:
            _NETWORKS[name] = trained_opponent(load(CONFIG), networks[name])
        return _NETWORKS[name](kind, uid)
    return {"tactic": lambda: TacticalPolicy(specs), "squad": lambda: SquadPolicy(specs),
            "pursuit": ContactPursuitPolicy}[name]()


def play(networks, job):
    """Return the score of the first policy, which sits in the given seat."""
    name, opponent, seed, side = job
    scenario = load(CONFIG).scenario
    state = first = initialize_game(
        scenario.training_map, scenario.specs, scenario.composition)
    session = GameSession(state, seed=seed, time_step=scenario.config.game.time_step,
                          max_steps=scenario.max_steps, rules_revision=scenario.rules_revision)
    policies, streams, slots = {}, {}, [0, 0]
    for unit in state.units:
        own = unit.team_id == side
        policies[unit.unit_id] = build(name if own else opponent, scenario.specs, networks,
                                       unit.unit_type.value, unit.unit_id)
        streams[unit.unit_id] = np.random.default_rng(np.random.SeedSequence(
            seed, spawn_key=(1 if own else 2, slots[unit.team_id])))
        slots[unit.team_id] += 1
    while session.outcome is None:
        state = session.step({
            unit.unit_id: session.decide_unit_action(
                unit.unit_id, {unit.unit_type: policies[unit.unit_id]}, streams[unit.unit_id])
            for unit in state.units if unit.lifecycle is Lifecycle.ACTIVE
        }).state
    return EpisodeScoring.from_initial_state(first).scores(state)[side]


def summarize(scores):
    """Average both seats of each seed before measuring uncertainty."""
    pairs = [fmean(scores[i:i + 2]) for i in range(0, len(scores), 2)]
    return {
        "mean": fmean(pairs), "standard_error": stdev(pairs) / sqrt(len(pairs)),
        "by_seat": [fmean(scores[::2]), fmean(scores[1::2])],
        "wins": sum(score > 0 for score in scores), "draws": sum(score == 0 for score in scores),
        "losses": sum(score < 0 for score in scores), "scores": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=48)
    parser.add_argument("--first-seed", type=int, default=20000)
    parser.add_argument("--policies", nargs="+", default=["tactic", "squad"],
                        choices=("tactic", "squad", "pursuit"))
    parser.add_argument("--opponents", nargs="+", default=["tactic", "pursuit"])
    parser.add_argument("--networks", nargs="*", default=[], metavar="NAME=CHECKPOINT",
                        help="Frozen networks that --opponents can name")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    networks = {name: Path(path) for name, path in
                (item.split("=", 1) for item in args.networks)}
    if unknown := set(args.opponents) - networks.keys() - {"tactic", "squad", "pursuit"}:
        parser.error(f"unknown opponents: {sorted(unknown)}")
    if args.seeds < 2 or args.output.exists():
        parser.error("use at least two seeds and a new output file")
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    sets = [(name, opponent) for name in args.policies for opponent in args.opponents]
    jobs = [(*pair, seed, side) for pair in sets for seed in seeds for side in (0, 1)]
    with Pool(args.workers) as pool:
        scores = pool.map(partial(play, networks), jobs, chunksize=2)
    size, results = 2 * args.seeds, []
    for i, (name, opponent) in enumerate(sets):
        result = summarize(scores[i * size:(i + 1) * size])
        results.append({"policy": name, "opponent": opponent, **result})
        print(f"{name} against {opponent}: {result['mean']:+.3f} "
              f"(SE {result['standard_error']:.3f}), {result['wins']} wins, "
              f"{result['draws']} draws, {result['losses']} losses")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "version": 1, "seeds": list(seeds), "results": results,
        "networks_sha256": {name: sha256(path.read_bytes()).hexdigest()
                            for name, path in networks.items()},
        "config_sha256": sha256(CONFIG.read_bytes()).hexdigest(),
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": environment("torch"),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
