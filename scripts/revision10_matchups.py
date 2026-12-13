"""Run small, predeclared equal-budget revision 10 matchup probes; no training."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copy2

from gmcs.actions import Action, Direction
from gmcs.config import load_unit_setup
from gmcs.game_state import GameState, TeamState
from gmcs.provenance import archive_source, environment
from gmcs.scoring import surviving_values
from gmcs.session import GameSession
from gmcs.terrain import TerrainMap
from gmcs.units import Lifecycle, UnitState, UnitType
from gmcs.yaml_io import load_yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "fixed_rev10.yaml"
STEPS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
# First roster is the hypothesized winner. Coordinates are zero-based row, column.
CASES = {
    "ships_vs_tanks": (("ship", [(7, 3), (8, 3), (9, 3)], 90),
                       ("tank", [(7, 5), (8, 5), (9, 5), (10, 5)], 270), None),
    "tanks_vs_drones": (("tank", [(14, 14), (14, 15), (14, 16), (14, 17)], 180),
                        ("drone", [(17, 14), (17, 15), (17, 16), (17, 17),
                                   (18, 14), (18, 15)], 0), None),
    "drones_vs_ships": (("drone", [(6, 4), (7, 5), (8, 6), (9, 6)], 270),
                        ("ship", [(8, 2), (9, 2)], 90), (8, 2)),
}


def run_case(terrain, specs, config, name, mirror, swap, seed):
    left, right, goal = CASES[name]
    units = []
    starts = []
    for side, (kind, cells, facing) in enumerate((left, right)):
        team = side ^ swap
        kind = UnitType(kind)
        for cell in cells:
            position = (31 - cell[0], 31 - cell[1]) if mirror else cell
            heading = (facing + 180 * mirror) % 360
            unit = UnitState(len(units), team, kind, position, heading, specs[kind].health)
            units.append(unit)
            starts.append({"id": unit.unit_id, "team": team, "type": kind.value,
                           "cell": position, "orientation": heading})
    state = GameState(terrain, specs, (TeamState(0), TeamState(1)), tuple(units))
    initial_values = surviving_values(state)
    if initial_values[0] <= 0 or initial_values[0] != initial_values[1]:
        raise ValueError("Matchup rosters must have equal positive starting value")
    session = GameSession(state, seed=seed, time_step=config["time_step"],
                          max_steps=config["max_steps"], rules_revision=10)
    goal = ((31 - goal[0], 31 - goal[1]) if mirror else goal) if goal else None
    action_counts = {kind: 0 for kind in ("attack", "move", "idle")}
    while session.outcome is None:
        actions = {}
        for unit in state.units:
            if unit.lifecycle is not Lifecycle.ACTIVE:
                continue
            mask = session.action_mask(unit.unit_id)
            if mask.targets:
                action = Action.attack(min(mask.targets))
            elif name == "drones_vs_ships" and unit.team_id == swap and goal is not None:
                options = []
                for direction, (dr, dc), allowed in zip(Direction, STEPS, mask.moves):
                    if allowed:
                        distance = ((unit.position[0] + dr - goal[0]) ** 2
                                    + (unit.position[1] + dc - goal[1]) ** 2)
                        current = ((unit.position[0] - goal[0]) ** 2
                                   + (unit.position[1] - goal[1]) ** 2)
                        if distance < current:
                            options.append((distance, list(Direction).index(direction), direction))
                action = Action.move(min(options)[2]) if options else Action.idle()
            else:
                action = Action.idle()
            actions[unit.unit_id] = action
            action_counts[action.kind.value] += 1
        state = session.step(actions).state
    values = surviving_values(state)
    return {"case": name, "mirror": mirror, "swap": swap, "seed": seed,
            "hypothesized_team": swap, "starting_units": starts, "initial_values": initial_values,
            "goal": goal, "ticks": session.tick,
            "winner": session.outcome.winning_team_id, "reason": session.outcome.reason.value,
            "surviving_values": values, "action_counts": action_counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "rev10-matchups")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = load_yaml(CONFIG)
    unit_file = CONFIG.parent / config["units"]
    map_file = CONFIG.parent / config["map"]
    map_data = load_yaml(map_file)
    terrain = TerrainMap.from_ascii(map_data["rows"], start=tuple(map_data["start"]))
    specs, _ = load_unit_setup(unit_file)
    for path in (CONFIG, unit_file, map_file, Path(__file__)):
        copy2(path, args.output / path.name)
    rows = [run_case(terrain, specs, config, name, mirror, swap, seed)
            for name in CASES for mirror in (False, True) for swap in (0, 1)
            for seed in config["seeds"]]
    record = {"protocol_version": 1,
              "policy": ("Attack lowest-ID legal target; otherwise idle, except drones in "
                         "drones_vs_ships move toward fixed goal if legal and closer, "
                         "compass-order ties. Goal is initially occupied, so movement may "
                         "stall. No pivot."),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "environment": environment(), "source": archive_source(args.output), "trials": rows}
    (args.output / "results.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    for name in CASES:
        selected = [r for r in rows if r["case"] == name]
        wins = sum(r["winner"] == r["hypothesized_team"] for r in selected)
        draws = sum(r["winner"] is None for r in selected)
        print(f"{name}: hypothesized winner {wins}/{len(selected)}, draws {draws}")


if __name__ == "__main__":
    main()
