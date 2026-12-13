"""Replay and compare tactical and contact-pursuit policies on Les Trois Passes."""

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from statistics import mean

from evaluate_contact_policy import ContactEpisodes, write_json
from evaluate_revision10 import CONFIG, load_scenario, play

from gmcs.contact_policy import ContactPursuitPolicy
from gmcs.provenance import archive_source, environment
from gmcs.tactical_policy import TacticalPolicy


class ContactAudit:
    """Track encounter timing and participation from authorized reports."""

    def __init__(self):
        self.teams = (ContactEpisodes(0), ContactEpisodes(1))
        self.quiet_ticks = 0

    def record(self, tick, reports, actions, outcomes):
        for team in self.teams:
            team.record(tick, reports, actions, outcomes)
        if not any(m.current and m.contact.team_id != report.own_unit.team_id
                   for report in reports.values() for m in report.contacts):
            self.quiet_ticks += 1

    def finish(self):
        for team in self.teams:
            team.finish()

    def results(self, match):
        hits = [unit["attacks_hit"] for unit in match["metrics"]["units"]]
        return {
            "quiet_ticks": self.quiet_ticks,
            "units_with_contact": sum(len(team.result()["by_unit"]) for team in self.teams),
            "units_with_hit": sum(bool(count) for count in hits),
            "contacts": {team.team: team.result() for team in self.teams},
        }


def run(scenario, output, *, replay_seed=42):
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    inputs.mkdir()
    replays = output / "replays"
    replays.mkdir()
    for path in scenario.inputs:
        copyfile(path, inputs / path.name)
    here = Path(__file__)
    runners = [here, here.with_name("evaluate_contact_policy.py"),
               here.with_name("evaluate_revision10.py")]
    for path in runners:
        copyfile(path, output / path.name)
    trials = [(seed, condition, seat) for seed in scenario.seeds
              for condition, seat in (("pursuit", 0), ("tactical", 0),
                                      ("mixed", 0), ("mixed", 1))]
    write_json(output / "manifest.json", {
        "version": 1, "rules_revision": 10, "trials": trials,
        "trial_fields": ["seed", "condition", "tactical_seat_for_mixed"],
        "source": archive_source(output), "runtime": environment(),
        "input_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs.iterdir()},
        "runner_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in runners},
        "rng": "Revision 10 runner with the same role, slot and decision-tick streams",
    })
    matches = []
    for seed, condition, seat in trials:
        policies = {}
        for unit in scenario.initial.units:
            tactical = condition == "tactical" or (condition == "mixed" and unit.team_id == seat)
            policies[unit.unit_id] = (
                TacticalPolicy(scenario.initial.specs) if tactical else ContactPursuitPolicy()
            )
        name = f"seed-{seed}-{condition}-seat-{seat}"
        replay = replays / name if seed == replay_seed else None
        audit = ContactAudit()
        # Team 0 owns the same RNG stream in all conditions, including seat swaps.
        match = play(scenario, seed, 0, 10, replay, unit_policies=policies, collector=audit)
        match.update(condition=condition, tactical_seat=seat if condition == "mixed" else None,
                     **audit.results(match))
        write_json(output / f"{name}.json", match)
        matches.append(match)
        print(f"{len(matches)}/{len(trials)} {name} ({match['ticks']} ticks)", flush=True)

    mixed = [m for m in matches if m["condition"] == "mixed"]
    summary = {"matches": matches, "mixed_tactical_mean_score": mean(
        m["scores"][m["tactical_seat"]] for m in mixed
    )}
    write_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay-seed", type=int, default=42)
    args = parser.parse_args(argv)
    run(load_scenario(args.config), args.output, replay_seed=args.replay_seed)


if __name__ == "__main__":
    main()
