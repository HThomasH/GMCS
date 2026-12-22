"""Summarize the frozen-student evaluation and its training-only labels."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from rev11_imitation_prepare import ROOT


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def role_summary(games, name):
    matches = [game[name] for game in games]
    counts = Counter()
    for match in matches:
        counts.update(match["counts"])
    timing = {}
    for field in ("first_contact_tick", "first_legal_attack_tick",
                  "first_attack_tick", "first_hit_tick"):
        observed = [m[field] for m in matches if m[field] is not None]
        timing[field] = {
            "games": len(observed), "median": median(observed) if observed else None,
        }
    with_shot = [m for m in matches if m["first_ready"] is not None]
    delay = [m["first_attack_tick"] - m["first_ready"]["tick"] for m in with_shot
             if m["first_attack_tick"] is not None]
    student_probe = [m["student_on_legal_attack_observations"] for m in matches]
    counts_by_type = defaultdict(Counter)
    for m in matches:
        for kind, choices in m["by_type"].items():
            counts_by_type[kind].update(choices)
    return {
        "counts": counts, "counts_by_type": counts_by_type,
        "timing": timing, "games_with_a_legal_shot": len(with_shot),
        "games_using_the_first_legal_tick": sum(
            bool(m["first_ready"]["attacked"]) for m in with_shot
        ),
        "nonresponse_games_with_legal_shot": len(with_shot) - len(delay),
        "median_ticks_to_use_a_legal_shot": median(delay) if delay else None,
        "contact_episodes": sum(m["contact_episodes"] for m in matches),
        "episodes_with_hit": sum(m["episodes_with_hit"] for m in matches),
        "student_probe_on_role_observations": {
            key: sum(p[key] for p in student_probe) for key in student_probe[0]
        },
    }


def outcomes(games):
    return dict(Counter(
        "draw" if g["winner"] is None else "win" if g["winner"] == g["student_side"] else "loss"
        for g in games
    ))


def label_summary(records):
    by_type = defaultdict(Counter)
    for row in records:
        counts = by_type[row["kind"]]
        label = row["action"]
        counts["rows"] += 1
        if label == 0:
            counts["idle"] += 1
        elif label < 9:
            counts["move"] += 1
        elif label < len(row["mask"]) - 8:
            counts["attack"] += 1
        else:
            counts["pivot"] += 1
        if any(row["mask"][9:-8]):
            counts["legal_attack_rows"] += 1
    return by_type


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    total_games = []
    seeds = []
    for seed in (42, 43, 44):
        run = args.output / f"seed-{seed}"
        evaluation = read(run / "evaluation.json")
        games = evaluation["games"]
        demos = read(run / "demos" / "manifest.json")
        training = read(run / "warm" / "imitation.json")
        dataset = read(run / "demos" / "demonstrations.json")
        assert len(games) == 8
        assert {int(match["seed"]) for match in games}.isdisjoint(
            {int(t["seed"]) for t in demos["protocol"]["trials"]}
        )
        total_games.extend(games)
        seeds.append({
            "seed": seed, "score": fmean(g["score"] for g in games),
            "outcomes": outcomes(games),
            "scores_by_seat": {side: fmean(g["score"] for g in games if g["student_side"] == side)
                               for side in (0, 1)},
            "demonstrations": {
                "games": demos["metrics"]["episodes"], "ticks": demos["metrics"]["steps"],
                "label_counts": label_summary(dataset["records"]), "samples": demos["samples"],
                "supervised_steps": sum(
                    s["optimizer_steps"] for s in training["policies"].values()
                ),
                "evaluated_slot_steps": training["policies"]["init-0"]["optimizer_steps"],
                "timing": read(run / "timing.json"),
            },
            "student": role_summary(games, "student"), "teacher": role_summary(games, "teacher"),
            "eval_ticks": sum(g["ticks"] for g in games),
            "eval_seconds": sum(g["seconds"] for g in games),
        })
    summary = {
        "seed_results": seeds, "games": len(total_games),
        "mean_student_score": fmean(r["score"] for r in seeds),
        "outcomes": outcomes(total_games),
        "student": role_summary(total_games, "student"),
        "teacher": role_summary(total_games, "teacher"),
        "test_games": 0, "ppo_optimizer_steps": 0, "evolution_generations": 0,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
