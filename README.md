# GMCS

GMCS is an academic research project. It compares autonomous units with a team led by one
AI in a fictional grid-based strategy game. A fast simulator plays the games, reinforcement
learning trains the teams, and viewers replay the matches.

## Current research

The current goal is an AI that starts as a simple scripted policy, then learns by
reinforcement (PPO) to beat it. All games use the fixed map Les Trois Passes with game
rules revision 11.

| Step | Where to read |
| --- | --- |
| Scripted base, simple and easy to explain | [Tactical policy](docs/tactical_policy.md), then [squad policy](docs/squad_policy.md) with two more rules |
| Training protocols and results | [Reinforcement learning on the tactical policy](docs/individual_tactical_ppo.md) |
| One AI commanding the whole team, against independent units | [Centralized control](docs/centralized_control.md) |
| Larger teams, from 8 to 64 units (proposal) | [From 8 to 64 units a team](docs/scaling.md) |
| How the simulator works and is checked | [Architecture](docs/architecture.md#the-simulator) |
| Decisions and next steps | [Continuity notes](continuity.md) |

To resume on a new computer or in a new project, start with
[the cloud handoff](CLOUD_HANDOFF.md).

## Install and run

Use Python 3.11 or newer and a C compiler (`gcc` or `clang`), which the simulator needs. In a terminal, clone the repository and create an
isolated Python environment for its dependencies.

```sh
git clone https://github.com/HThomasH/GMCS.git
cd GMCS
python3 -m venv .venv
```

In PowerShell, activate it with `.\.venv\Scripts\Activate.ps1`. On Linux or
macOS, use `source .venv/bin/activate`. From the repository root, install the
package and development tools, print the example plan, and run the test suite.

```sh
python3 -m pip install -e ".[dev]"
python3 -m gmcs configs/example.yaml
python3 -m pytest
```

The example prints four JSON records, one per line, covering two replicates and
two decision modes, decentralized and centralized. Within each replicate, compare the `scenario_seed` fields
to check pairing. Edit the YAML to change the grid dimensions, root seed,
replicate count or modes. Grid dimensions describe the planned game input.
Generating a plan does not allocate a grid.

For use as a library, install with `python -m pip install .`. The base
dependencies are NumPy and PyYAML. The optional `learning` extra adds PyTorch.

## Train a team

Tanks, ships and drones each have their own network. Training starts from a scripted policy:

```sh
python -m pip install -e ".[dev,learning]"
python -m gmcs.individual configs/individual_rev11_tactical_ppo_long.yaml --seed 42 --output runs/tactical-ppo-long/seed-42
```

Use `--until 1` to stop after the first generation, and the original command with `--resume` to
continue. Profiles with a `trained_opponents` section, such as `configs/pilot8_centralized.yaml`, need the
frozen networks listed there. Those checkpoints are not in the repository.

Earlier experiments keep their own documents. Their code was removed with the Python engine and
stays in [commit `bd62768`](https://github.com/HThomasH/GMCS/tree/bd62768).

| Experiment | Outcome |
| --- | --- |
| [ERL pilots](docs/individual.md) on procedural maps, then on the fixed map | No sustained improvement |
| [Revision 10 profile](docs/individual_rev10.md) and its [behavior audit](docs/rev10_pilot_behavior.md) | Pivots, private fire sectors and a 360-tick limit |
| [Imitation of the pursuit policy](docs/individual_imitation.md) and its [audit](docs/rev11_imitation_audit.md) | Below its teacher |
| [Corrections to the pursuit policy](docs/individual_rule_residual.md) | One root of three beat the rule |

The [reward and loss audit](docs/reward_loss_audit.md) covers the objective, analytical checks
and CPU/CUDA costs of the first pilot.

## Stage 11 · Train on Cue Duel

The evolutionary reinforcement learning loop runs on a small two-player
benchmark. Each player sees a private binary cue and earns a point for matching
it. These commands exercise the learner without training any GMCS units or
controllers. Run them from the repository root in the activated environment.

```sh
python -m pip install -e ".[dev,learning]"
python -m gmcs.erl configs/erl.yaml --output runs/cue
python benchmarks/erl.py runs/cue
```

The first command also enables the PyTorch tests. The training command saves
the configuration, generation metrics and checkpoints under a new directory.
The benchmark reads that run, computes the exact probability of matching a cue
and times serial and parallel collection. The final test score measures the
mean point difference per round against two fixed opponents.

Use `--device cuda` with a CUDA-enabled PyTorch build. To test resumption,
pause a separate run at generation 3 and continue with the same settings.

```sh
python -m gmcs.erl configs/erl.yaml --output runs/paused --until 3
python -m gmcs.erl configs/erl.yaml --output runs/paused --resume
```

See the [Stage 11 protocol](docs/erl.md) for budgets, ablations, isolation,
benchmark results and requirements for another task.

## Island terrain

The terrain example uses a 64 × 64 square grid. In `configs/terrain.yaml`,
`island_fraction` controls the share of the grid occupied by land and mountains.
`mountain_fraction` controls the share of that island occupied by mountains.
Set the mountain fraction to zero for a mountain-free island.

```python
from gmcs.config import load_config
from gmcs.experiments import plan_trials
from gmcs.terrain import Passage
from gmcs.terrain_generation import generate_map

config = load_config("configs/terrain.yaml")
trial = next(plan_trials(config))
terrain = generate_map(trial.scenario_seed, config.game.terrain)
print(terrain.starts)
assert terrain.is_passable(terrain.starts[0], Passage.GROUND)
```

`terrain.cells` provides a read-only NumPy grid. Use `terrain_at((row, column))`
to query a cell's terrain and `is_passable(cell, Passage.WATER)` to check water
passage. To use a handcrafted map, pass text to `TerrainMap.from_ascii` from
`gmcs.terrain`. Write `.` for land, `~` for water and `^` for mountains. The
game specification includes a complete example and the validation rules.

## Play a game

`gmcs.simulator` plays the game with [revision 11 rules](docs/game_specification.md). It is
written in C and compiled the first time you use it. Continue the terrain example:

```python
from gmcs.actions import Action
from gmcs.config import load_unit_setup
from gmcs.initialization import initialize_game
from gmcs.simulator import Brain, Game, World

specs, composition = load_unit_setup("configs/units.yaml")
units = initialize_game(terrain, specs, composition).units
world = World(terrain, specs, time_step=0.5, max_steps=360, capacity=8)
brains = [Brain(("squad", "tactical")[unit.team_id]) for unit in units]
game = Game(world, units, brains, seed=2026)

while not game.over:
    actions = game.decide()  # One legal action per active unit.
    game.step(actions)
print(game.tick, game.outcome, game.score)
```

`initialize_game` places team 0 and mirrors it for team 1. Pass `positions`, a mapping from
`UnitType` to cells, to choose team 0's cells. `capacity` is the largest number of units per team. A network
keeps the team size it was trained for, and reads the nearest units in a larger team.

You can replace any action before `step`, for example `actions[0] = Action.move("n")`,
`Action.attack(unit_id)`, `Action.pivot("e")` or `Action.idle()`. A unit without an action
idles, and an illegal action raises an error. `game.look(unit_id)` returns what that unit knows:
visible cells, contacts, old sightings, legal moves, turns and targets. `game.units` returns the
current state and `game.score` the score of team 0.

The scripted policies are `pursuit`, `tactical` and `squad`, from the simplest to the strongest.

## Watch a game

From the repository root with GMCS installed, run:

```sh
python examples/rule_based_match.py --open
```

One tank, one ship and one drone per team fight on an 8 × 8 island. The squad policy plays
against the pursuit policy. The command writes the viewer, the recording and a summary under
`runs/rule-based-match/`. Omit `--open` to run without a browser.

The viewer works offline. It shows terrain, team colors, unit types and health, and hatches the
field of view of each team. Click a unit, on the map or in the list, to see only its field of view
and the enemies it sees. The View menu can also show the game as one unit sees it, with its last
sightings, or as a team's units see it together. This combined view is only for the spectator.
The example shows how to record any game with `ReplayRecorder` and `render_replay`.

A realistic 3D viewer is in [`prototypes/viewer3d/`](prototypes/viewer3d/README.md).

## Google Colab

In a fresh Python 3.11+ Colab runtime with repository access, run this cell.
The editable install makes GMCS available to the notebook kernel. A CPU runtime
is sufficient.

```python
!git clone https://github.com/HThomasH/GMCS.git
%cd GMCS
%pip install -e ".[dev]"
```

In a second cell, use the same API as the terminal entry point.

```python
from gmcs.config import load_config
from gmcs.experiments import plan_trials

config = load_config("configs/example.yaml")
trials = list(plan_trials(config))
print(trials[0])
```

To run Stage 11 from the repository directory in Colab, use a fresh output
directory. Save the entire directory to persistent storage before a runtime
reset if you need to resume.

```python
%pip install -e ".[learning]"
!python -m gmcs.erl configs/erl.yaml --output runs/colab-cue
!python benchmarks/erl.py runs/colab-cue
```

## Project map

| Location | Purpose |
| --- | --- |
| [src/gmcs/simulator.c](src/gmcs/simulator.c) and [simulator.py](src/gmcs/simulator.py) | The game: rules, sight, scripted policies and networks at play |
| [src/gmcs](src/gmcs/) | Terrain, units, configuration, recordings and paired trials |
| [src/gmcs/individual](src/gmcs/individual/) | Learned teams and training profiles |
| [src/gmcs/erl](src/gmcs/erl/) | The learning loop: PPO, opponents and checkpoints |
| [configs](configs/) | Map, units and training profiles |
| [scripts](scripts/) | Evaluation of trained teams |
| [prototypes/viewer3d](prototypes/viewer3d/README.md) | The 3D viewer and its website |
| [tests](tests/) | Game rules, reference games, component boundaries and training |
| [Architecture](docs/architecture.md) | Dependency directions, simulator, design trade-offs |
| [Gameplay specification](docs/game_specification.md) | Authoritative home for approved mechanics and open game questions |
| [Contributor guidelines](AGENTS.md) | Permanent development and research practices |
