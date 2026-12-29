# GMCS

GMCS is an academic research project for comparing decentralized, centralized and
hierarchical decision-making in a fictional grid-based strategy game. It prepares
paired trial plans, builds the terrain and runs headless game episodes. Each replicate
assigns the same scenario seed to every selected architecture and a separate
policy seed to each one.

## Resume from GitHub

Start with [the cloud handoff](CLOUD_HANDOFF.md) for the current experiment
status, instructions for a new ChatGPT project and links to the archived
checkpoints, demonstrations and replays.

## Install and run

Use Python 3.11 or newer. In a terminal, clone the repository and create an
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

The example prints six JSON records, one per line, covering two replicates and
three decision modes. Within each replicate, compare the `scenario_seed` fields
to check pairing. Edit the YAML to change the grid dimensions, root seed,
replicate count or modes. Grid dimensions describe the planned game input.
Generating a plan does not allocate a grid.

For use as a library, install with `python -m pip install .`. The base
dependencies are NumPy and PyYAML. The optional `learning` extra adds PyTorch.

## Stage 12 · Train individual policies

The [revision 10 training profile](docs/individual_rev10.md) uses Les Trois
Passes with pivots, private incoming fire sectors and a 360-tick limit.
It includes a paired inference command for checking the complete setup.

The [rule-initialized profile](docs/individual_rule_residual.md) starts learned
units at the scripted pursuit behavior and trains corrections to it.
The current [tactical PPO profile](docs/individual_tactical_ppo.md) starts from the
stronger tactical policy and learns when to use short maneuvers.
The [squad policy](docs/squad_policy.md) improves that tactical policy with two simple rules.

See the [reward and loss audit](docs/reward_loss_audit.md) for the current
objective, analytical checks and measured CPU/CUDA costs.

The [Stage 12 pilot](docs/individual.md) trains a roster of tank, ship and drone
policies on procedural GMCS maps. Each type has its own goal selector and
goal-conditioned execution model. Each unit acts on its own report. The
simulation rules and unit catalog are unchanged.

The user approved the fixed 32 x 32 map
[Les Trois Passes](configs/les_trois_passes.yaml) on 12 December 2026.
The [version 2 experiment](configs/individual_fixed.yaml) uses it for training
and selection fitness, with separate procedural 32 x 32 validation and test
maps that exclude its terrain hash. Version 1 remains unchanged. See the
[fixed-map protocol](docs/individual.md#approved-fixed-map-experiment).
The user also approved four tanks, two ships and two drones per side and
120 ticks at 0.5 seconds per tick, for a maximum of 60 seconds. The fixed
experiment uses [units_fixed.yaml](configs/units_fixed.yaml) with unchanged
unit statistics. Its ERL budget remains provisional. Use a new output
directory and do not resume incompatible earlier checkpoints. The
[approved ERL pilot](docs/individual.md#approved-erl-pilot) has a separate
[configuration](configs/individual_pilot.yaml) and
[launcher](scripts/run_individual_pilot.py) for seeds 42, 43 and 44, totaling
852 matches. Start with `python scripts/run_individual_pilot.py --seed 42 --until 1`
and continue with the same output path and `--resume`. The completed campaign
ran 852 matches. Mean validation score changed from -0.070023 to -0.076389,
so the exploratory progress criterion failed. Final test mean was -0.079282
with no wins, 48 draws and 24 losses. See [the results](docs/individual.md#completed-pilot-results).

After all three seeds finish, generate the report with
`python scripts/summarize_individual_pilot.py --output runs/erl-pilot`.

The recommendation for future experiments is one fixed map for all four phases,
with separate evaluation seeds and reversed seats, leaving generalization for
later. This is not enabled by default and changes no existing configuration.
A separate inference-only
[post hoc diagnostic](docs/individual.md#post-hoc-fixed-map-diagnostic) of
the existing G1/G5 champions on Les Trois Passes completed 144 matches.
Validation mean increased by +0.009838, mainly from seed 44. Fixed-map test
mean was -0.076389, with no wins, 47 draws and 25 losses. This post hoc
diagnostic proves no learning gain and preserves the original failed criterion.
Verification passed 390 tests and seven subtests, with Ruff passing.

From the activated project environment, use a fresh output directory.

```sh
python -m pip install -e ".[dev,learning,notebook]"
python -m gmcs.individual configs/individual.yaml --output runs/stage12-cpu
```

Use `--device cuda` for a CUDA-enabled runtime. Use `--until 1` to stop after
the first generation and repeat the original command with `--resume` in
place of `--until 1` to finish. The [diagnostic notebook](notebooks/individual.ipynb)
can start or resume this CPU run, check map separation, restore each exported
component, and plot validation and test scores.

In Colab, upload a checkout containing Stage 12 and run these cells from
the project root. Keep the output directory on persistent storage when
you need the artifacts after the runtime ends.

```python
%cd /content/GMCS
%pip install -e ".[learning,notebook]"
!python -m gmcs.individual configs/individual.yaml --output runs/stage12-cpu
```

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

## Run the paired architecture pilot

From the activated environment at the repository root, run a short headless
check across both configured scenarios:

```sh
python -m gmcs.runner configs/terrain.yaml --units configs/units.yaml --max-steps 2 --output runs/paired-smoke
```

In `python -m gmcs.runner`, use a version 2 experiment YAML and choose a new
output directory. Remove `--max-steps 2` to use the 70-tick limit. The earlier
`python -m gmcs` entry point prints a plan and also supports version 1 YAML.
The runner executes each listed mode twice with the same initial state per
replicate, once with the treatment on each side. The opposing team always uses
the autonomous random-legal baseline.

The pilot uses the same deterministic rule-based tactics on the treatment team
in all three modes. Decentralized units choose their own goals and actions.
The centralized controller computes coordinated goals internally and directly
submits all of its team's actions. The hierarchical controller delivers the
same coordinated goals to its units, which choose and submit their own actions.
The two controlled routes therefore serve as a calibration pair expected to
produce the same submitted actions. The pilot has zero training steps and all
decisions run every tick until termination. These results exercise the control
interfaces. A study of architecture quality needs a separate evaluation design.
See the [protocol details](docs/architecture.md#paired-pilot-protocol).

Start with `manifest.json`, which links each episode's trace, summary and
shared scenario snapshot. Read terminal scores, draw status, first enemy
contact, damage, survival, activity and decision counts in the per-episode
summary. JSONL traces include seeds, controller assignments, downlinks and
submitted actions. The output also preserves both YAML inputs, the runtime
versions and a SHA-256 identified source archive. Extract the archive and
put its `src` directory on `PYTHONPATH` to use that code with the recorded
Python version and runtime dependencies. Keep the two archived YAML inputs
with it when rerunning the pilot.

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

## Initialize teams and inspect state

Edit `configs/units.yaml` to configure the tank, ship and drone specifications
and the counts used by each team. Continue the terrain example above with the
same `terrain` variable.

```python
import json

from gmcs.config import load_unit_setup
from gmcs.initialization import initialize_game
from gmcs.state_io import state_from_dict, state_to_dict

specs, composition = load_unit_setup("configs/units.yaml")
state = initialize_game(terrain, specs, composition)
for unit in state.units_for_team(0):
    print(unit.unit_type, unit.position, unit.health)

snapshot = json.dumps(state_to_dict(state))
restored = state_from_dict(json.loads(snapshot))
assert restored == state
```

For authored positions, pass `positions` to `initialize_game` as a mapping
from `UnitType` to the requested cells for team 0. Team 1's cells follow by
rotation. `get_unit(unit_id)` and `occupant_at(cell)` return the authoritative
unit records. Call `state.validate()` after directly editing mutable fields
to check cross-unit and terrain constraints.

## Resolve simultaneous movement

The same proposal interface accepts input from human controllers and learned
policies. Pass a mapping from unit ID to one compass direction. Omitted units
wait. Continue the previous examples with `state` and `config`.

```python
from numpy.random import default_rng

from gmcs.movement import Direction, resolve_movement

rng = default_rng(trial.scenario_seed)
unit = state.units_for_team(0)[0]
result = resolve_movement(
    state, {unit.unit_id: Direction.E}, rng, time_step=config.game.time_step
)
print(result.outcomes[unit.unit_id])
state = result.state
```

Keep the generator across steps to replay a sequence of tie breaks. Set
`game.time_step` in `configs/terrain.yaml` to change the simulation step in
seconds. It defaults to 0.25. One proposal may move a unit one cell, so choose
a step small enough to sample the configured movement speeds.

## Query visibility and resolve interactions

`gmcs.perception` provides terrain line of sight with `has_line_of_sight`,
cell visibility with `can_see_cell`, and visible active units with
`visible_unit_ids`. Edit vision range, interaction range, field of view,
attack frequency and damage in `configs/units.yaml`.

The interaction API reports legal targets and processes explicit requests.
This example submits the request for unit 0 to attack unit 4 in the state
from the previous examples. The outcome reports whether the request succeeded.

```python
from gmcs.interactions import legal_target_ids, resolve_interactions

step = config.game.time_step
print(legal_target_ids(state, 0, time_step=step))
result = resolve_interactions(state, {0: 4}, time_step=step)
print(result.outcomes[0])
state = result.state
```

## Run and replay an episode

The engine accepts joint actions from a script, a human controller or a policy
adapter. Continue the terrain and initialization examples to start from a
fresh procedural scenario. To start from a handcrafted scenario, use a
`TerrainMap.from_ascii` map when calling `initialize_game`.

```python
from gmcs.engine import Action, GameEngine
from gmcs.movement import Direction

initial = initialize_game(terrain, specs, composition)
engine = GameEngine(
    initial, seed=2026, time_step=config.game.time_step, max_steps=2
)
engine.step({0: Action.move(Direction.E)})
result = engine.step()  # All active units idle.
print(result.event.tick, result.event.elapsed_time, result.event.outcome)

recorded = engine.history
engine.reset()
for event in recorded:
    engine.step(event.actions)
assert engine.history == recorded
assert engine.state == result.state
```

Use `Action.attack(target_id)` to submit an attack or `Action.idle()` to
record an explicit idle. Each tick resolves moves first and checks attacks
against the resulting positions. `event.outcomes` records each action's
status and `event.destroyed_unit_ids` lists newly destroyed units. The episode
ends by team elimination or the step limit. Read `engine.outcome` to check
whether it ended before submitting another tick. A terminal outcome includes the
end reason and the team with greater surviving point value. Equal values are a
draw, indicated by `outcome.is_draw`.

## Run a policy with a restricted view

Use `GameSession` when policies make decisions. The session captures reports at
reset and after each successful step. A policy receives its report and the random
generator supplied by the runner. Unit reports include the public terrain, the
unit's own state and specification, a visibility mask, and current and historical
sightings. Controllers receive the reports of their assigned direct units.

```python
from numpy.random import default_rng

from gmcs.communication import Controller, Instruction
from gmcs.session import GameSession

unit = initial.units[0]
session = GameSession(
    initial,
    seed=2026,
    time_step=config.game.time_step,
    max_steps=2,
    controllers=(Controller(0, unit.team_id),),
    assignments={unit.unit_id: 0},
)

def choose_action(report, rng):
    return Action.idle()

session.set_instruction(0, unit.unit_id, Instruction(goal=unit.position))
action = session.decide_unit(unit.unit_id, choose_action, default_rng(97))
result = session.step({unit.unit_id: action})
```

In decentralized play, omit controllers and assignments. For direct centralized play,
call `decide_controller` with a policy that returns a mapping of direct unit IDs
to actions and pass the batch to `step`. For hierarchical play, the controller
returns a mapping of direct unit IDs to instructions. Deliver the batch with
`assign_goals` before calling the local unit policies for the same tick. Direct
controller and unit actions both use the acting unit's tick-start mask.

## Compose unit policies and assign goals

`GameSession.decide_unit_action` selects a `UnitPolicies` bundle by unit type.
Unassigned units call its goal selector. For assigned units, deliver controller
instructions with `assign_goals` before collecting unit actions. The movement,
target and action callables work in both modes. Controllers receive only the
reports of their direct subordinates.

```python
from gmcs.goals import Goal
from gmcs.policies import UnitPolicies
from gmcs.units import UnitType

def choose_goal(inputs, rng):
    return Goal.hold()

def no_proposal(inputs, rng):
    return None

def choose_primary(inputs, move, target, rng):
    return Action.idle()

def assign_destinations(report, rng):
    return {
        unit_report.own_unit.unit_id: Instruction(Goal.hold())
        for unit_report in report.unit_reports
        if unit_report.own_unit.lifecycle == "active"
    }

by_type = {
    UnitType(unit.unit_type): UnitPolicies(
        choose_goal, no_proposal, no_proposal, choose_primary,
    ),
}
rng = default_rng(97)
session.assign_goals(0, assign_destinations, rng)
action = session.decide_unit_action(unit.unit_id, by_type, rng)
```

`Goal.goto(x, y)` takes column and row. Its `destination` uses grid indexing
`(row, column)`. Existing `Instruction(goal=(row, column))` inputs are accepted
and normalized. `UnitReport.goal` now returns a `Goal` or `None`. Use
`session.action_mask(unit_id)` to read tick-start eligibility. The modular
policy also receives any movement restriction from its goal.

## Score an episode and record metrics

Build the score baseline once from the starting state. The default reward
is each team's change in normalized score. A training runner can supply another
callable with the same transition signature. Evaluation checks the snapshots
against the consecutive engine events for the same trajectory.

```python
from gmcs.evaluation import collect_metrics
from gmcs.rewards import ScoreDeltaReward
from gmcs.scoring import EpisodeScoring

previous = engine.reset()
scoring = EpisodeScoring.from_initial_state(previous)
reward = ScoreDeltaReward(scoring)

while engine.outcome is None:
    step = engine.step()  # A runner can supply a joint action batch here.
    print(reward(previous, step.event.actions, step.state))
    previous = step.state

metrics = collect_metrics(initial, previous, engine.history)
print(engine.outcome, scoring.scores(previous))
print(metrics.units, metrics.teams)
```

## Run a baseline and watch the replay

The [revision 10 behavior comparison](docs/revision10_evaluation.md) pairs
the previous behavior with a directional fire response on Les Trois Passes.
It uses the new 360-tick scenario and records standalone replays.

The reference policy factories return interchangeable `UnitPolicies` bundles.

- `random_legal_policies()` samples uniformly from the effective legal move, attack and idle actions.
- `stationary_policies()` always idles.
- `rule_based_policies()` attacks the lowest-ID legal target, holds during
  cooldown while an enemy stays in sight and range, or follows a shortest
  route around terrain and observed blockers.

Continue the session example to record a complete episode. Use the same bundles
in a session without controller assignments for an autonomous run.

```python
from pathlib import Path

from gmcs.reference_policies import direct_destination_controller, random_legal_policies
from gmcs.replay import ReplayRecorder
from gmcs.visualization import render_replay

state = session.reset()
recorder = ReplayRecorder(state, observers=(unit.unit_id,))
by_type = dict.fromkeys(UnitType, random_legal_policies())
rng = default_rng(97)
while True:
    if session.outcome is None:
        session.assign_goals(0, direct_destination_controller, rng)
    recorder.capture(
        state,
        tick=session.tick,
        outcome=session.outcome,
        reports=(session.report_for_unit(member.unit_id) for member in state.units),
    )
    if session.outcome is not None:
        break
    actions = {
        member.unit_id: session.decide_unit_action(member.unit_id, by_type, rng)
        for member in state.units
        if member.health > 0
    }
    state = session.step(actions).state

output = Path("runs")
output.mkdir(exist_ok=True)
recording = output / "baseline-replay.json"
recording.write_text(recorder.to_json(), encoding="utf-8")
viewer = output / "baseline-replay.html"
viewer.write_text(render_replay(recording.read_text(encoding="utf-8")), encoding="utf-8")
```

Open `runs/baseline-replay.html` in a browser to play or seek through the
recorded ticks. The template in `src/gmcs/replay_viewer.html` opens with links
to the generated example and these instructions. The full view shows terrain,
team colors, unit types, health
and assigned goals. When the recording has observers, it also hatches the field of
view of each team in its color. Click a unit, on the map or in the list, to see only
its field of view and the enemies it sees. The View menu can also show the game as one
recorded observer sees it, with its last sightings, or as a team's observers see it
together. This combined view is only for the spectator. Units never receive it.
Pass every unit ID in `observers` to see complete fields of view. The status bar shows
the episode's global score and outcome in every view. The HTML works offline
and can also be downloaded from Colab. You can recreate it from the JSON without
running the episode again.

## Watch a complete rule-based match

From the repository root with GMCS installed, run:

```sh
python examples/rule_based_match.py --open
```

The demo deploys one tank, one ship, and one drone per team on an 8 × 8 island.
It uses the same rule-based unit policies and destination controller for
both teams. Use **Play** to watch the match or seek to ticks 10 and 19 to
see both drones and then both tanks destroyed. The ships reach their assigned
destinations at tick 26 and begin patrolling the coast. They destroy each other
at tick 41 and the match ends in a draw.

The command writes the offline viewer, recording, and match summary under
`runs/rule-based-match/`. Omit `--open` to run headlessly. In Colab, run
`!python examples/rule_based_match.py` and download
`runs/rule-based-match/replay.html` to watch it in a browser.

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
| [src/gmcs](src/gmcs/) | Terrain, game engine, typed component interfaces, configuration and paired trials |
| [configs/terrain.yaml](configs/terrain.yaml) | Example terrain and experiment settings |
| [configs/units.yaml](configs/units.yaml) | Example unit statistics and team composition |
| [configs/erl.yaml](configs/erl.yaml) | Stage 11 population, PPO, evaluation and self-play budgets |
| [tests](tests/) | Configuration, component boundaries and headless smoke tests |
| [Architecture](docs/architecture.md) | Dependency directions, design trade-offs and experimental controls |
| [Gameplay specification](docs/game_specification.md) | Authoritative home for approved mechanics and open game questions |
| [System audit](docs/system_audit.md) | Review of the implementation and its known limits |
| [Engine benchmark](docs/engine_benchmark.md) | Headless engine throughput and how to measure it |
| [Contributor guidelines](AGENTS.md) | Permanent development and research practices |
