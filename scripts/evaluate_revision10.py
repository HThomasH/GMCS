"""Compare a directional response with the baseline on the fixed Les Trois Passes map."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
from shutil import copyfile
from statistics import mean
from time import perf_counter

from numpy.random import PCG64, Generator, SeedSequence

from gmcs.actions import Action, ActionKind, Direction
from gmcs.config import load_unit_setup
from gmcs.evaluation import collect_metrics
from gmcs.game_state import GameState
from gmcs.initialization import initialize_game
from gmcs.interactions import InteractionStatus
from gmcs.policies import UnitDecisionInput
from gmcs.provenance import archive_source, environment
from gmcs.reference_policies import rule_based_policies
from gmcs.replay import ReplayRecorder
from gmcs.scoring import EpisodeScoring
from gmcs.session import GameSession
from gmcs.terrain import TerrainMap
from gmcs.units import Lifecycle, UnitType
from gmcs.visualization import render_replay
from gmcs.yaml_io import load_yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "fixed_rev10.yaml"
MAP_SHA256 = "53c0b282e592b60d2b5284c4ba2252806c69e443d9760f07d9bfcd153ace37e3"
HEADINGS = {direction: index * 45 for index, direction in enumerate(Direction)}


@dataclass(frozen=True)
class Scenario:
    initial: GameState
    inputs: tuple[Path, ...]
    time_step: float
    max_steps: int
    seeds: tuple[int, ...]
    rules_revision: int


def load_scenario(path: Path) -> Scenario:
    data = load_yaml(path)
    if not isinstance(data, dict) or set(data) != {
        "version", "rules_revision", "map", "units", "time_step", "max_steps", "seeds",
    } or type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("Expected fixed scenario schema 1")
    if (
        type(data["rules_revision"]) is not int or data["rules_revision"] != 10
        or type(data["max_steps"]) is not int or data["max_steps"] != 360
        or type(data["time_step"]) is not float or data["time_step"] != 0.5
    ):
        raise ValueError("Expected revision 10 with 360 half-second ticks")
    seeds = data["seeds"]
    if (
        not isinstance(seeds, list) or not seeds
        or any(type(seed) is not int or not 0 <= seed < 2**64 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Expected a nonempty list of unique unsigned 64-bit seeds")

    refs = (data["map"], data["units"])
    if any(type(name) is not str or Path(name).name != name or name in {"", ".", ".."}
           for name in refs) or len({path.name, *refs}) != 3:
        raise ValueError("Use distinct local file names for the map and unit catalog")
    map_path, units_path = (path.parent / ref for ref in refs)
    layout = load_yaml(map_path)
    if not isinstance(layout, dict) or set(layout) != {"version", "start", "rows"} or (
        type(layout["version"]) is not int or layout["version"] != 1
    ):
        raise ValueError("Expected fixed map schema 1")
    terrain = TerrainMap.from_ascii(layout["rows"], start=tuple(layout["start"]))
    if sha256(terrain.cells.tobytes()).hexdigest() != MAP_SHA256 or terrain.starts != (
        (25, 15), (5, 15),
    ):
        raise ValueError("Expected the approved Les Trois Passes layout and starts")
    specs, composition = load_unit_setup(units_path)
    approved = {UnitType.TANK: 4, UnitType.SHIP: 2, UnitType.DRONE: 2}
    if composition != approved:
        raise ValueError("Expected four tanks, two ships and two drones per side")
    return Scenario(
        initialize_game(terrain, specs, composition), (path, map_path, units_path),
        data["time_step"], data["max_steps"], tuple(seeds), data["rules_revision"],
    )


@dataclass(frozen=True)
class ContactPolicy:
    """Prefer a legal shot, turn when cued and otherwise choose a legal move uniformly."""

    respond_to_cue: bool

    def decide(self, inputs: UnitDecisionInput, rng: Generator, *, autonomous: bool) -> Action:
        report, mask = inputs.report, inputs.mask
        targets = mask.targets
        if targets:
            return Action.attack(targets[int(rng.integers(len(targets)))])
        direction = report.incoming_fire_direction if self.respond_to_cue else None
        if direction is not None and report.own_unit.unit_type != UnitType.DRONE:
            angle = abs((HEADINGS[direction] - report.own_unit.orientation + 180) % 360 - 180)
            if angle > report.own_spec.field_of_view / 2:
                pivot = Action.pivot(direction)
                if mask.allows(pivot):
                    return pivot
        directions = mask.directions
        if directions:
            return Action.move(directions[int(rng.integers(len(directions)))])
        return Action.idle()


def _generator(seed: int, *stream: int) -> Generator:
    return Generator(PCG64(SeedSequence(seed, spawn_key=stream)))


def play(scenario: Scenario, seed: int, treatment_team: int, revision: int, replay: Path | None,
         *, treatment_policy=None, opponent_policy=None, unit_policies=None, collector=None):
    start = perf_counter()
    initial = scenario.initial
    engine_seed = int(_generator(seed, 0).bit_generator.random_raw())
    session = GameSession(
        initial, seed=engine_seed, time_step=scenario.time_step, max_steps=scenario.max_steps,
        rules_revision=revision,
    )
    experimental = dict.fromkeys(
        UnitType, treatment_policy if treatment_policy is not None
        else ContactPolicy(respond_to_cue=revision == 10),
    )
    reference = dict.fromkeys(
        UnitType, opponent_policy if opponent_policy is not None else rule_based_policies(),
    )
    unit_streams = {}
    observers = []
    for role, team in enumerate((treatment_team, 1 - treatment_team)):
        for slot, unit in enumerate(initial.units_for_team(team)):
            unit_streams[unit.unit_id] = (1, role, slot)
            if role == 0 or opponent_policy is not None or unit_policies is not None:
                observers.append(unit.unit_id)
    recorder = (
        ReplayRecorder(initial, observers=observers, rules_revision=session.rules_revision)
        if replay is not None else None
    )
    state = initial
    if recorder is not None:
        recorder.capture(
            state, tick=0, outcome=session.outcome,
            reports=(session.report_for_unit(unit_id) for unit_id in observers),
        )
    telemetry = {
        team.team_id: {
            "first_visibility_tick": None, "first_attack_tick": None, "first_hit_tick": None,
            "actions": Counter(), "outcomes": Counter(), "cues": Counter(),
            "attacks_after_cue": 0, "hits_after_cue": 0,
            "attacks_after_pivot": 0, "hits_after_pivot": 0,
        }
        for team in initial.teams
    }
    previous_pivots = set()
    trace = []
    encountered = {}
    while True:
        actions, cues, reports = {}, {}, {}
        for unit in state.units:
            if unit.lifecycle is not Lifecycle.ACTIVE:
                continue
            report = session.report_for_unit(unit.unit_id)
            reports[unit.unit_id] = report
            log = telemetry[unit.team_id]
            if log["first_visibility_tick"] is None and any(
                item.current and item.contact.team_id != unit.team_id for item in report.contacts
            ):
                log["first_visibility_tick"] = session.tick
            if session.outcome is not None:
                continue
            direction = report.incoming_fire_direction
            if direction is not None:
                log["cues"][direction] += 1
                cues[unit.unit_id] = direction
            bundle = experimental if unit.team_id == treatment_team else reference
            if unit_policies is not None:
                bundle = {unit.unit_type: unit_policies[unit.unit_id]}
            rng = _generator(seed, *unit_streams[unit.unit_id], session.tick)
            actions[unit.unit_id] = session.decide_unit_action(unit.unit_id, bundle, rng)
        if session.outcome is not None:
            break
        stepped = session.step(actions)
        if collector is not None:
            collector.record(session.tick - 1, reports, actions, stepped.event.outcomes)
        pivots = set()
        for unit in state.units:
            unit_id = unit.unit_id
            if unit_id not in actions:
                continue
            action = actions[unit_id]
            status = stepped.event.outcomes[unit_id]
            log = telemetry[unit.team_id]
            log["actions"][action.kind] += 1
            log["outcomes"][status] += 1
            if status == "pivoted":
                pivots.add(unit_id)
                if unit.team_id == treatment_team:
                    encountered.setdefault("first_treatment_pivot_tick", stepped.event.tick)
            if action.kind is not ActionKind.ATTACK:
                continue
            if log["first_attack_tick"] is None:
                log["first_attack_tick"] = stepped.event.tick
            hit = status is InteractionStatus.HIT
            if hit and log["first_hit_tick"] is None:
                log["first_hit_tick"] = stepped.event.tick
            for label, preceding in (("cue", cues), ("pivot", previous_pivots)):
                if unit_id in preceding:
                    log[f"attacks_after_{label}"] += 1
                    log[f"hits_after_{label}"] += int(hit)
        previous_pivots = pivots
        state = stepped.state
        if recorder is not None:
            trace.append({
                "tick": stepped.event.tick,
                "actions": {unit_id: asdict(action) for unit_id, action in actions.items()},
                "outcomes": dict(stepped.event.outcomes),
                "decision_cues": cues,
                "destroyed": stepped.event.destroyed_unit_ids,
            })
            recorder.capture(
                state, tick=session.tick, outcome=session.outcome,
                reports=(session.report_for_unit(unit_id) for unit_id in observers),
                pivoted_unit_ids=tuple(sorted(pivots)),
            )

    if recorder is not None:
        recording = recorder.to_json()
        replay.with_suffix(".json").write_text(recording, encoding="utf-8")
        replay.with_suffix(".html").write_text(render_replay(recording), encoding="utf-8")
        with replay.with_suffix(".jsonl").open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "seed": seed, "engine_seed": engine_seed, "rules_revision": revision,
                "max_steps": scenario.max_steps, "time_step": scenario.time_step,
                "initial_state": "initialize_game using archived scenario inputs",
            }) + "\n")
            for record in trace:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
    if collector is not None:
        collector.finish()
    elapsed = perf_counter() - start
    score = EpisodeScoring.from_initial_state(initial).scores(state)
    return {
        "seed": seed, "engine_seed": engine_seed, "treatment_team": treatment_team,
        "rules_revision": revision, "ticks": session.tick, "seconds": elapsed,
        "outcome": asdict(session.outcome), "scores": score, "telemetry": telemetry,
        "metrics": asdict(collect_metrics(initial, state, session.history)),
        "replay": replay.with_suffix(".html").relative_to(replay.parent.parent).as_posix()
        if replay is not None else None,
        **encountered,
    }


def run(scenario: Scenario, output: Path, *, after_match=None) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    inputs.mkdir()
    replay_dir = output / "replays"
    replay_dir.mkdir()
    for source in scenario.inputs:
        copyfile(source, inputs / source.name)
    runner = output / Path(__file__).name
    copyfile(Path(__file__), runner)
    trials = [
        {"seed": seed, "treatment_team": team, "rules_revision": revision}
        for seed, team, revision in product(scenario.seeds, (0, 1), (9, scenario.rules_revision))
    ]
    manifest = {
        "version": 1, "configuration": scenario.inputs[0].name, "trials": trials,
        "map_sha256": MAP_SHA256, "time_step": scenario.time_step, "max_steps": scenario.max_steps,
        "input_sha256": {
            path.name: sha256(path.read_bytes()).hexdigest() for path in inputs.iterdir()
        },
        "runner_sha256": sha256(runner.read_bytes()).hexdigest(),
        "source": archive_source(output), "runtime": environment(),
        "policy_stream": "PCG64 SeedSequence(seed, spawn_key=(1, role, slot, decision_tick))",
        "engine_stream": "First PCG64 raw value from SeedSequence(seed, spawn_key=(0,))",
        "control": "Rules revision 9 with the new catalog, duration and map",
        "treatment": "Rules revision 10 with the hit-cued pivot policy",
        "baseline_policy": "Uniform over legal attacks, otherwise over legal moves, else idle",
        "opponent_policy": "Fixed built-in autonomous rule-based policy",
        "first_event_ticks": "Visibility uses report tick. Attack and hit use result tick.",
        "followup_window": "Attack on the decision with a cue, or immediately after a pivot",
    }
    _write_json(output / "manifest.json", manifest)
    records = []
    started = perf_counter()
    for trial in trials:
        seed, team, revision = (trial[key] for key in ("seed", "treatment_team", "rules_revision"))
        match_id = f"seed-{seed}-team-{team}-rev-{revision}"
        replay = replay_dir / match_id if seed == scenario.seeds[0] else None
        result = play(scenario, seed, team, revision, replay)
        _write_json(output / f"{match_id}.json", result)
        records.append(result)
        if after_match is not None:
            after_match(len(records), len(trials), match_id, result)

    paired = []
    for control, treatment in zip(records[::2], records[1::2], strict=True):
        team = treatment["treatment_team"]
        paired.append({
            "seed": treatment["seed"], "treatment_team": team,
            "score_control": control["scores"][team], "score_treatment": treatment["scores"][team],
            "score_delta": treatment["scores"][team] - control["scores"][team],
            "pivots": treatment["telemetry"][team]["outcomes"]["pivoted"],
        })
    summary = {
        "matches": records, "paired": paired,
        "mean_score_delta": mean(item["score_delta"] for item in paired),
        "wall_seconds": perf_counter() - started,
    }
    _write_json(output / "summary.json", summary)
    return summary


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    scenario = load_scenario(args.config)
    run(scenario, args.output, after_match=lambda done, total, name, result: print(
        f"{done}/{total} {name} ({result['ticks']} ticks)",
        flush=True,
    ))


if __name__ == "__main__":
    main()
