"""Play a small match between two scripted teams and write a replay for the browser."""

import argparse
import json
import webbrowser
from collections import Counter
from pathlib import Path

from gmcs.actions import ActionKind
from gmcs.config import load_unit_setup
from gmcs.initialization import initialize_game
from gmcs.replay import ReplayRecorder
from gmcs.simulator import Brain, Game, World
from gmcs.terrain import TerrainMap
from gmcs.units import Lifecycle, UnitType
from gmcs.visualization import render_replay

ROOT = Path(__file__).resolve().parents[1]
ISLAND = """\
~~~~~~~~
~~....~~
~~....~~
~~.^^.~~
~~.^^.~~
~~....~~
~~....~~
~~~~~~~~
"""


def run_match(seed: int = 57) -> tuple[str, dict]:
    """Oppose the squad policy (team 0) to the pursuit policy (team 1)."""
    specs, _ = load_unit_setup(ROOT / "configs" / "units.yaml")
    terrain = TerrainMap.from_ascii(ISLAND)
    units = initialize_game(
        terrain, specs, dict.fromkeys(UnitType, 1),
        positions={UnitType.TANK: [(1, 2)], UnitType.SHIP: [(1, 1)], UnitType.DRONE: [(2, 2)]},
    ).units
    world = World(terrain, specs, time_step=0.5, max_steps=70, capacity=3)
    game = Game(world, units, [Brain(("squad", "pursuit")[u.team_id]) for u in units], seed=seed)
    recorder = ReplayRecorder(game, observers=range(len(units)))
    hits, destroyed = Counter(), []
    while not game.over:
        actions = game.decide()
        for unit_id in game.step(actions):
            hits[units[unit_id].unit_type.value] += 1
        recorder.capture([i for i, a in actions.items() if a.kind is ActionKind.PIVOT])
        for unit in game.units:
            if unit.lifecycle is Lifecycle.DESTROYED and unit.unit_id in actions:
                destroyed.append({"tick": game.tick, "id": unit.unit_id, "team": unit.team_id,
                                  "type": unit.unit_type.value})
    return recorder.to_json(), {
        "seed": seed, "ticks": game.tick, "outcome": game.outcome.reason,
        "winner": game.outcome.winner, "score": game.score, "hits": hits, "destroyed": destroyed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "rule-based-match")
    parser.add_argument("--open", action="store_true", help="Open the replay in a browser")
    arguments = parser.parse_args()
    recording, summary = run_match()
    arguments.output.mkdir(parents=True, exist_ok=True)
    (arguments.output / "replay.json").write_text(recording, encoding="utf-8")
    (arguments.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    viewer = arguments.output / "replay.html"
    viewer.write_text(render_replay(recording), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Replay: {viewer.resolve()}")
    if arguments.open:
        webbrowser.open(viewer.resolve().as_uri())


if __name__ == "__main__":
    main()
