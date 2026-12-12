"""Run the paired, headless architecture pilot and archive its inputs and decisions."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import TextIO

from numpy.random import PCG64, Generator, SeedSequence

from gmcs.actions import Action, ActionMask
from gmcs.communication import Controller, ControllerReport, Instruction
from gmcs.config import Mode, load_config, load_unit_setup
from gmcs.evaluation import collect_metrics
from gmcs.experiments import Trial, plan_trials
from gmcs.game_state import GameState
from gmcs.initialization import initialize_game
from gmcs.policies import UnitDecisionInput, UnitPolicies
from gmcs.provenance import archive_source, environment
from gmcs.reference_policies import (
    direct_destination_controller,
    random_legal_policies,
    rule_based_policies,
)
from gmcs.scoring import EpisodeScoring
from gmcs.session import GameSession
from gmcs.state_io import state_to_dict
from gmcs.terrain_generation import generate_map
from gmcs.units import Lifecycle, UnitType

PROTOCOL_VERSION = 1


def _stream_seed(root: int, *key: int) -> int:
    low, high = SeedSequence(root, spawn_key=key).generate_state(2)
    return int(low) | (int(high) << 32)


def _generator(seed: int) -> Generator:
    return Generator(PCG64(seed))


def _decide_direct(
    report: ControllerReport,
    rng: Generator,
    *,
    masks: dict[int, ActionMask],
    prior_plan: dict[int, Instruction],
    tactics: UnitPolicies,
) -> dict[int, Action]:
    # Keep goal state in the controller. No instructions go to the session.
    reports = tuple(
        replace(unit, goal=prior_plan[unit.own_unit.unit_id].goal)
        if unit.own_unit.unit_id in prior_plan else unit
        for unit in report.unit_reports
    )
    prior_plan.update(direct_destination_controller(replace(report, unit_reports=reports), rng))
    actions = {}
    for unit in reports:
        unit_id = unit.own_unit.unit_id
        if unit_id in masks:
            local = replace(unit, goal=prior_plan[unit_id].goal)
            actions[unit_id] = tactics.decide(
                UnitDecisionInput(local, masks[unit_id]), rng, autonomous=False,
            )
    return actions


def run_episode(
    initial: GameState,
    trial: Trial,
    *,
    treatment_team: int,
    time_step: float,
    max_steps: int,
    trace: TextIO,
) -> dict:
    """Run one side of a trial, writing the routing and each submitted batch as JSONL."""
    team_ids = {team.team_id for team in initial.teams}
    if type(treatment_team) is not int or treatment_team not in team_ids:
        raise ValueError("Treatment team must identify one of the scenario's two teams")
    opponent_team = next(iter(team_ids - {treatment_team}))
    treatment = sorted(unit.unit_id for unit in initial.units_for_team(treatment_team))
    treatment_ids = set(treatment)
    opponent = sorted(unit.unit_id for unit in initial.units_for_team(opponent_team))
    controlled = trial.mode is not Mode.DECENTRALIZED
    assignments = dict.fromkeys(treatment, treatment_team) if controlled else {}
    controllers = (Controller(treatment_team, treatment_team),) if controlled else ()
    engine_seed = _stream_seed(trial.scenario_seed, 0)
    controller_seed = _stream_seed(trial.policy_seed, 3) if controlled else None
    unit_seeds = {
        unit_id: _stream_seed(trial.scenario_seed, 1, slot)
        for slot, unit_id in enumerate(opponent)
    }
    if trial.mode is not Mode.CENTRALIZED:
        unit_seeds.update({
            unit_id: _stream_seed(trial.policy_seed, 2, slot)
            for slot, unit_id in enumerate(treatment)
        })
    unit_rngs = {unit_id: _generator(seed) for unit_id, seed in unit_seeds.items()}
    controller_rng = _generator(controller_seed) if controller_seed is not None else None
    session = GameSession(
        initial, seed=engine_seed, time_step=time_step, max_steps=max_steps,
        controllers=controllers, assignments=assignments,
    )
    rule_bundle = rule_based_policies()
    treatment_policies = dict.fromkeys(UnitType, rule_bundle)
    opponent_policies = dict.fromkeys(UnitType, random_legal_policies())
    state = initial
    controller_calls = 0
    unit_calls = dict.fromkeys(unit_seeds, 0)
    planning_evaluations = 0
    messages = 0
    internal_goals: dict[int, Instruction] = {}
    _write_json_line(trace, {
        "kind": "episode",
        "protocol_version": PROTOCOL_VERSION,
        "trial": asdict(trial),
        "treatment_team": treatment_team,
        "opponent_team": opponent_team,
        "time_step": time_step,
        "max_steps": max_steps,
        "engine_seed": engine_seed,
        "controller_seed": controller_seed,
        "unit_seeds": unit_seeds,
        "controllers": [asdict(controller) for controller in controllers],
        "assignments": assignments,
        "action_sources": {
            unit_id: "direct_controller" if trial.mode is Mode.CENTRALIZED else "unit"
            for unit_id in treatment
        } | dict.fromkeys(opponent, "unit"),
    })

    while session.outcome is None:
        active = {unit.unit_id for unit in state.units if unit.lifecycle is Lifecycle.ACTIVE}
        active_treatment = [unit_id for unit_id in treatment if unit_id in active]
        actions: dict[int, Action] = {}
        instructions: dict[int, Instruction] = {}
        if controller_rng is not None:
            controller_calls += 1
            if trial.mode is Mode.HIERARCHICAL:
                instructions = session.assign_goals(
                    treatment_team, direct_destination_controller, controller_rng,
                )
                messages += len(instructions)
            else:
                masks = {unit_id: session.action_mask(unit_id) for unit_id in active_treatment}

                actions.update(session.decide_controller(
                    treatment_team,
                    lambda report, rng: _decide_direct(
                        report, rng, masks=masks, prior_plan=internal_goals, tactics=rule_bundle,
                    ),
                    controller_rng,
                ))
                planning_evaluations += len(actions)

        dispatched_units = sorted(active & unit_rngs.keys())
        for unit_id in dispatched_units:
            policies = treatment_policies if unit_id in treatment_ids else opponent_policies
            actions[unit_id] = session.decide_unit_action(unit_id, policies, unit_rngs[unit_id])
            unit_calls[unit_id] += 1
        result = session.step(actions)
        _write_json_line(trace, {
            "kind": "tick",
            "tick": result.event.tick,
            "controller_called": controlled,
            "unit_calls": dispatched_units,
            "instructions": {
                unit_id: asdict(instruction) for unit_id, instruction in instructions.items()
            },
            "central_goals": {
                unit_id: asdict(internal_goals[unit_id].goal) for unit_id in active_treatment
            } if trial.mode is Mode.CENTRALIZED else {},
            "actions": {unit_id: asdict(action) for unit_id, action in actions.items()},
            "action_outcomes": dict(result.event.outcomes),
            "destroyed_unit_ids": result.event.destroyed_unit_ids,
        })
        state = result.state

    outcome = session.outcome
    return {
        "outcome": asdict(outcome),
        "draw": outcome.is_draw,
        "scores": EpisodeScoring.from_initial_state(initial).scores(state),
        "decisions": {
            "controller_calls": controller_calls,
            "unit_calls": unit_calls,
            "central_tactical_evaluations": planning_evaluations,
            "downlink_instructions": messages,
        },
        "metrics": asdict(collect_metrics(initial, state, session.history)),
        "final_state_sha256": _state_digest(state),
    }


def _state_digest(state: GameState) -> str:
    return hashlib.sha256(json.dumps(state_to_dict(state), sort_keys=True).encode()).hexdigest()


def _write_json_line(stream: TextIO, record: dict) -> None:
    stream.write(json.dumps(record, sort_keys=True))
    stream.write("\n")


def _write_json(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_experiment(config_path: Path, units_path: Path, output: Path, *, max_steps: int) -> None:
    """Materialize one scenario per replicate and run every selected mode on both sides."""
    config = load_config(config_path)
    if config.game.terrain is None:
        raise ValueError("Experimental execution requires version 2 terrain settings")
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    specs, composition = load_unit_setup(units_path)
    trials = list(plan_trials(config))
    output.mkdir(parents=True, exist_ok=False)
    (output / "experiment.yaml").write_bytes(config_path.read_bytes())
    (output / "units.yaml").write_bytes(units_path.read_bytes())
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "inputs": {"experiment": "experiment.yaml", "units": "units.yaml"},
        "source": archive_source(output),
        "environment": environment(),
        "time_step": config.game.time_step,
        "max_steps": max_steps,
        "decision_cadence_ticks": 1,
        "training_steps": 0,
        "treatment_policy": "rule_based_policies",
        "controller_planner": "direct_destination_controller",
        "opponent_policy": "random_legal_policies",
        "trial_plan": [asdict(trial) for trial in trials],
        "episodes": [],
    }
    replicate = None
    for trial in trials:
        if trial.replicate != replicate:
            replicate = trial.replicate
            initial = initialize_game(
                generate_map(trial.scenario_seed, config.game.terrain), specs, composition,
            )
            initial_file = f"scenario-{replicate}.json"
            _write_json(output / initial_file, state_to_dict(initial))
        for team in initial.teams:
            stem = f"replicate-{replicate}-{trial.mode.value}-team-{team.team_id}"
            trace_file = f"{stem}.jsonl"
            with (output / trace_file).open("w", encoding="utf-8", newline="\n") as trace:
                summary = run_episode(
                    initial, trial, treatment_team=team.team_id, time_step=config.game.time_step,
                    max_steps=max_steps, trace=trace,
                )
            summary_file = f"{stem}.json"
            _write_json(output / summary_file, summary)
            manifest["episodes"].append({
                "replicate": replicate,
                "mode": trial.mode,
                "treatment_team": team.team_id,
                "initial_state": initial_file,
                "trace": trace_file,
                "summary": summary_file,
            })
    _write_json(output / "manifest.json", manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--units", type=Path, default=Path("configs/units.yaml"))
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--max-steps", type=int, default=70)
    args = parser.parse_args()
    try:
        run_experiment(args.config, args.units, args.output, max_steps=args.max_steps)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(args.output / "manifest.json")


if __name__ == "__main__":
    main()
