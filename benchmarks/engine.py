"""Time a deterministic headless episode with the engine's tick log enabled."""

import argparse
import os
import platform
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import numpy as np

from gmcs.config import load_unit_setup
from gmcs.engine import Action, EndReason, GameEngine
from gmcs.game_state import GameState, TeamState
from gmcs.movement import Direction
from gmcs.terrain import TerrainMap
from gmcs.units import UnitState, UnitType

GRID_SIZE = 36
TIME_STEP = 0.25
ENGINE_SEED = 673
WORKLOAD_SEED = 901
MOVE_PERIOD = 8
UNIT_SETUP = Path(__file__).resolve().parents[1] / "configs" / "units.yaml"


def scenario() -> GameState:
    water_edge = "~" * GRID_SIZE
    land_row = "~" + "." * (GRID_SIZE - 2) + "~"
    terrain = TerrainMap.from_ascii([water_edge, *([land_row] * (GRID_SIZE - 2)), water_edge])
    source_specs, _ = load_unit_setup(UNIT_SETUP)
    specs = {
        kind: replace(
            spec, health=1_000_000, interaction_range=6, field_of_view=360,
        )
        for kind, spec in source_specs.items()
    }

    units = []
    lanes = {
        UnitType.TANK: [(row, 16) for row in (4, 8, 24, 28)],
        UnitType.SHIP: [(0, 8), (0, 24), (35, 8), (35, 24)],
        UnitType.DRONE: [(row, 16) for row in (12, 16, 20, 32)],
    }
    for kind, positions in lanes.items():
        for row, column in positions:
            for team_id in range(2):
                units.append(UnitState(
                    unit_id=len(units),
                    team_id=team_id,
                    unit_type=kind,
                    position=(row, column + 3 * team_id),
                    orientation=90 + 180 * team_id,
                    health=specs[kind].health,
                ))
    return GameState(terrain, specs, (TeamState(0), TeamState(1)), tuple(units))


def build_workload(
    unit_count: int, ticks: int,
) -> tuple[list[dict[int, Action]], Counter[str]]:
    """Precompute lane movement, paired targets and idle choices."""
    rng = Random(WORKLOAD_SEED)
    phases = [rng.randrange(MOVE_PERIOD) for _ in range(unit_count)]
    batches = []
    counts: Counter[str] = Counter()
    for tick in range(ticks):
        batch = {}
        for unit_id, phase in enumerate(phases):
            if tick % MOVE_PERIOD == phase:
                # Move towards the paired opponent, then return eight ticks later.
                inward = tick // MOVE_PERIOD % 2 == 0
                east = inward == (unit_id % 2 == 0)
                batch[unit_id] = Action.move(Direction.E if east else Direction.W)
                counts["move"] += 1
            else:
                choice = rng.randrange(4)
                if choice < 2:
                    batch[unit_id] = Action.attack(unit_id ^ 1)
                    counts["attack"] += 1
                elif choice == 2:
                    batch[unit_id] = Action.idle()
                    counts["explicit idle"] += 1
                else:
                    counts["implicit idle"] += 1
        batches.append(batch)
    return batches, counts


def run_episode(engine: GameEngine, batches: list[dict[int, Action]]) -> float:
    start = perf_counter()
    for batch in batches:
        engine.step(batch)
    elapsed = perf_counter() - start
    if engine.tick != len(batches) or len(engine.history) != len(batches):
        raise RuntimeError("The engine did not execute and log every benchmark tick")
    return elapsed


def positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", type=positive_int, default=1000)
    parser.add_argument("--warmup-ticks", type=positive_int, default=200)
    parser.add_argument("--repeats", type=positive_int, default=5)
    args = parser.parse_args()

    state = scenario()
    unit_count = len(state.units)
    workload, counts = build_workload(unit_count, args.ticks)
    warmup, _ = build_workload(unit_count, args.warmup_ticks)
    run_episode(GameEngine(
        state, seed=ENGINE_SEED, time_step=TIME_STEP, max_steps=len(warmup),
    ), warmup)

    rates = []
    outcomes: Counter[str] = Counter()
    for _ in range(args.repeats):
        engine = GameEngine(
            state, seed=ENGINE_SEED, time_step=TIME_STEP, max_steps=len(workload),
        )
        seconds = run_episode(engine, workload)
        rates.append(args.ticks / seconds)
        if engine.outcome is None or engine.outcome.reason is not EndReason.TIME_LIMIT:
            raise RuntimeError("Expected the benchmark to reach its time limit")
        observed = Counter(
            status.value for event in engine.history for status in event.outcomes.values()
        )
        if observed.total() != args.ticks * unit_count:
            raise RuntimeError("Expected one logged outcome per unit per tick")
        if outcomes and observed != outcomes:
            raise RuntimeError("Benchmark repeats produced different outcome counts")
        outcomes = observed

    print(f"{platform.python_implementation()} {platform.python_version()}, NumPy {np.__version__}")
    print(f"{platform.platform()} ({platform.machine()}, {os.cpu_count()} logical CPUs)")
    print(f"Grid {GRID_SIZE} x {GRID_SIZE}, {unit_count} units, time step {TIME_STEP:g} s")
    print(f"Workload seed {WORKLOAD_SEED}, engine seed {ENGINE_SEED}")
    print(f"Warm-up {args.warmup_ticks} ticks, {args.repeats} repeats of {args.ticks} ticks")
    print("Proposals per repeat:", ", ".join(f"{kind}={count}" for kind, count in counts.items()))
    print("Outcomes per repeat:", ", ".join(
        f"{status}={count}" for status, count in sorted(outcomes.items())
    ))
    print("Ticks/s by repeat:", ", ".join(f"{rate:,.1f}" for rate in rates))
    print(f"Median {median(rates):,.1f} ticks/s, range {min(rates):,.1f}–{max(rates):,.1f}")


if __name__ == "__main__":
    main()
