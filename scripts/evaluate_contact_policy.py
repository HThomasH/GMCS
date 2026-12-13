"""Compare revision 10 contact policies without training on Les Trois Passes."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from shutil import copyfile
from time import perf_counter

from evaluate_revision10 import CONFIG, MAP_SHA256, ContactPolicy, load_scenario, play

from gmcs.actions import ActionKind
from gmcs.contact_policy import ContactPursuitPolicy
from gmcs.interactions import InteractionStatus
from gmcs.provenance import archive_source, environment


class ContactEpisodes:
    """Count contiguous current observer-target sightings and their conversions."""

    def __init__(self, team):
        self.team = team
        self.active = {}
        self.episodes = []

    def record(self, tick, reports, actions, outcomes):
        visible = set()
        for observer, report in reports.items():
            if report.own_unit.team_id != self.team or observer not in actions:
                continue
            for memory in report.contacts:
                if memory.current and memory.contact.team_id != self.team:
                    key = (observer, memory.contact.unit_id)
                    visible.add(key)
                    if key not in self.active:
                        self.active[key] = {
                            "observer": observer, "target": key[1], "start_tick": tick,
                            "end_tick": tick, "attack": False, "hit": False,
                        }
                    episode = self.active[key]
                    episode["end_tick"] = tick
                    action = actions[observer]
                    if action.kind is ActionKind.ATTACK and action.target_id == key[1]:
                        episode["attack"] = True
                        episode["hit"] |= outcomes[observer] is InteractionStatus.HIT
        for key in self.active.keys() - visible:
            self.episodes.append(self.active.pop(key))

    def finish(self):
        self.episodes.extend(self.active.values())
        self.active.clear()

    def result(self):
        by_unit = {}
        for episode in self.episodes:
            row = by_unit.setdefault(episode["observer"], Counter())
            row.update(episodes=1, attacks=int(episode["attack"]), hits=int(episode["hit"]))
        return {"episodes": self.episodes, "by_unit": by_unit,
                "total": {"episodes": len(self.episodes),
                          "attacks": sum(e["attack"] for e in self.episodes),
                          "hits": sum(e["hit"] for e in self.episodes)}}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(scenario, output, *, both_pursuit_seed=None, after_match=None):
    if both_pursuit_seed is not None and both_pursuit_seed not in scenario.seeds:
        raise ValueError("Both-pursuit seed must be in the scenario's seed list")
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    inputs.mkdir()
    replay_dir = output / "replays"
    replay_dir.mkdir()
    for source in scenario.inputs:
        copyfile(source, inputs / source.name)
    copyfile(Path(__file__), output / Path(__file__).name)
    runner = Path(__file__).with_name("evaluate_revision10.py")
    copyfile(runner, output / runner.name)
    trials = [{"seed": seed, "treatment_team": team, "condition": condition}
              for seed, team, condition in product(scenario.seeds, (0, 1),
                                                   ("baseline", "pursuit"))]
    if both_pursuit_seed is not None:
        trials = [{"seed": both_pursuit_seed, "treatment_team": 0, "condition": "both-pursuit"}]
    write_json(output / "manifest.json", {
        "version": 1, "trials": trials, "rules_revision": 10,
        "map_sha256": MAP_SHA256, "time_step": scenario.time_step,
        "max_steps": scenario.max_steps, "source": archive_source(output),
        "runtime": environment(), "configuration": scenario.inputs[0].name,
        "input_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs.iterdir()},
        "runner_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                          for p in (output / Path(__file__).name, output / runner.name)},
        "policy_stream": "PCG64 SeedSequence(seed, spawn_key=(1, role, slot, decision_tick))",
        "engine_stream": "First PCG64 raw value from SeedSequence(seed, spawn_key=(0,))",
        "baseline": "ContactPolicy with cue response",
        "opponent": (
            "ContactPursuitPolicy" if both_pursuit_seed is not None else "rule_based_policies"
        ),
        "episode_definition": ("Contiguous decision ticks with current observer-target visibility; "
                               "attack and hit refer to that target during the episode."),
        "tick_convention": "Contact uses decision tick; attacks and hits use result tick.",
    })
    results = []
    started = perf_counter()
    for trial in trials:
        seed, team, condition = (trial[k] for k in ("seed", "treatment_team", "condition"))
        name = f"seed-{seed}-team-{team}-{condition}"
        symmetric = condition == "both-pursuit"
        replay = replay_dir / name if seed == 42 or symmetric else None
        policy = ContactPolicy(True) if condition == "baseline" else ContactPursuitPolicy()
        collector = ContactEpisodes(team)
        result = play(scenario, seed, team, 10, replay, treatment_policy=policy,
                      opponent_policy=policy if symmetric else None,
                      collector=collector)
        result.update(condition=condition, contacts=collector.result())
        write_json(output / f"{name}.json", result)
        results.append(result)
        if after_match:
            after_match(len(results), len(trials), name, result)
    paired = []
    comparison = results if both_pursuit_seed is None else []
    for baseline, pursuit in zip(comparison[::2], comparison[1::2], strict=True):
        team = pursuit["treatment_team"]
        paired.append({"seed": pursuit["seed"], "treatment_team": team,
                       "score_delta": pursuit["scores"][team] - baseline["scores"][team],
                       "episode_delta": pursuit["contacts"]["total"]["episodes"]
                       - baseline["contacts"]["total"]["episodes"],
                       "hit_episode_delta": pursuit["contacts"]["total"]["hits"]
                       - baseline["contacts"]["total"]["hits"]})
    summary = {"matches": results, "paired": paired, "wall_seconds": perf_counter() - started}
    write_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--both-pursuit", type=int, metavar="SEED",
                        help="Play one match with the pursuit policy on both teams")
    args = parser.parse_args(argv)
    run(load_scenario(args.config), args.output, both_pursuit_seed=args.both_pursuit,
        after_match=lambda done, total, name, result: print(
            f"{done}/{total} {name} ({result['ticks']} ticks)", flush=True))


if __name__ == "__main__":
    main()
