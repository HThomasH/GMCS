"""Decide whether centralized control or independent units are stronger.

The rule is in docs/centralized_control.md. Every centralized network plays every independent
network, then both kinds play the same outside opponents.
This script never trains and never selects a network.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from math import sqrt
from pathlib import Path
from statistics import fmean, variance

import torch

from gmcs.erl.collection import Trial
from gmcs.erl.opponents import Stream, derive
from gmcs.erl.population import Candidate
from gmcs.individual.experiment import load, opponents, trained_opponent
from gmcs.individual.matches import collect

SCRIPTED = ("squad", "tactical", "pursuit")
# Two-sided 95% points of Student's t for 1 to 15 degrees of freedom.
STUDENT = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179,
           2.160, 2.145, 2.131)


def interval(center, error, freedom):
    return [center - STUDENT[freedom - 1] * error, center + STUDENT[freedom - 1] * error]


def decide(duels, panel):
    """Apply the rule. Networks are the sample, since games of one network are not independent.

    `duels[h][i]` holds the mean score of centralized network h against independent network i,
    from each seat. `panel[k]` is the mean score of centralized network k minus independent
    network k, on the same games.
    """
    count = len(panel)
    if count < 2 or len(duels) != count or any(len(row) != count for row in duels):
        raise ValueError("Expected the same number of networks for both systems, two or more")
    means = [[fmean(cell) for cell in row] for row in duels]
    rows, columns = [fmean(row) for row in means], [fmean(col) for col in zip(*means)]
    duel, outside = fmean(rows), fmean(panel)
    seats = [fmean(cell[side] for row in duels for cell in row) for side in (0, 1)]
    duel_range = interval(duel, sqrt((variance(rows) + variance(columns)) / count), count - 1)
    outside_range = interval(outside, sqrt(variance(panel) / count), count - 1)
    verdict = "undecided"
    if duel_range[0] > 0 and min(seats) > 0 and outside_range[1] >= 0:
        verdict = "centralized"
    elif duel_range[1] < 0 and max(seats) < 0 and outside_range[0] <= 0:
        verdict = "independent"
    return {"verdict": verdict, "duels": duel, "duels_95": duel_range, "duels_by_seat": seats,
            "outside": outside, "outside_95": outside_range}


def play(config, network, others, fixture_set, games):
    """Return the mean score of one network from each seat, against each opponent."""
    torch.set_num_threads(1)
    experiment = load(config)
    pool = opponents(experiment)
    pool.update({f"fixed/{name}": trained_opponent(experiment, path)
                 for name, path in others.items() if path})
    candidate = Candidate("network", trained_opponent(experiment, network).__self__)
    result = {}
    for name in others:
        trials = [Trial(derive(1000, Stream.DEMONSTRATION, fixture_set, i), f"fixed/{name}")
                  for i in range(games)]
        matches = collect(experiment.scenario, candidate, "validation", trials, pool, 1)
        result[name] = [fmean(m.score for m in matches[side::2]) for side in (0, 1)]
    return result


def compare(config, centralized, independent, unseen, *, fixture_set, games, workers):
    outside = {**dict.fromkeys(SCRIPTED), **unseen}
    rivals = {f"independent-{i}": path for i, path in enumerate(independent)}
    known = {sha256(path.read_bytes()).hexdigest() for path in load(config).inputs.values()}
    if any(sha256(path.read_bytes()).hexdigest() in known for path in unseen.values()):
        raise ValueError("An outside network was already used in training")
    jobs = [(config, path, {**rivals, **outside}, fixture_set, games) for path in centralized]
    jobs += [(config, path, outside, fixture_set, games) for path in independent]
    if workers == 1:
        results = [play(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(play, *zip(*jobs)))
    first, second = results[:len(centralized)], results[len(centralized):]
    duels = [[row[name] for name in rivals] for row in first]
    scores = [[fmean(fmean(row[name]) for name in outside) for row in rows]
              for rows in (first, second)]
    return {
        **decide(duels, [a - b for a, b in zip(*scores, strict=True)]),
        "fixture_set": fixture_set, "scenarios": games, "duel_scores": duels,
        "outside_scores": {"centralized": [{n: row[n] for n in outside} for row in first],
                           "independent": second},
        "sha256": {str(path): sha256(path.read_bytes()).hexdigest()
                   for path in (*centralized, *independent, *unseen.values())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--centralized", nargs="+", type=Path, required=True)
    parser.add_argument("--independent", nargs="+", type=Path, required=True,
                        help="Same number and order of training seeds as the centralized networks")
    parser.add_argument("--unseen", nargs="*", default=[], metavar="NAME=CHECKPOINT")
    parser.add_argument("--fixture-set", type=int, required=True)
    parser.add_argument("--games", type=int, default=100, help="Scenarios per pair of teams")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    unseen = {name: Path(path) for name, path in (item.split("=", 1) for item in args.unseen)}
    report = compare(args.config, args.centralized, args.independent, unseen,
                     fixture_set=args.fixture_set, games=args.games, workers=args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "verdict", "duels", "duels_95", "duels_by_seat", "outside", "outside_95")}, indent=2))


if __name__ == "__main__":
    main()
