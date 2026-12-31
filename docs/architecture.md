# Architecture

The simulator plays the game. It is written in C and holds the rules, what each unit
sees, the scripted policies, and the networks while they play. Python holds what is not
played: configuration, maps, training, evaluation and replays.

## Code and dependency direction

All modules live under `src/gmcs/`. The right column lists what each module imports.
`tests/test_boundaries.py` checks it.

| Module | Responsibility | Imports |
| --- | --- | --- |
| `yaml_io`, `provenance` | Read YAML with unique keys. Archive source and runtime versions. | PyYAML for YAML input |
| `terrain` | `TerrainMap` owns the immutable grid and validates it. | NumPy |
| `terrain_generation` | `generate_map(seed, settings)` builds an island. | terrain, NumPy |
| `units` | Unit types, their statistics and the record of one unit. | terrain |
| `game_state` | A valid arrangement of units on a map. | terrain, units |
| `initialization` | Place both mirrored teams, in one group or several. | game_state, terrain, units, NumPy |
| `timing`, `actions` | Validate the tick duration. Define one unit's action for one tick. | Standard library |
| `config` | Load experiment settings, units and handmade maps from YAML. | terrain, terrain_generation, units, timing, yaml_io |
| `experiments`, `__main__` | Pair settings and seeds, then print the plan. | config, NumPy |
| `simulator` with `simulator.c` and `network.c` | Play the game: rules, sight, memory, scripted policies, maneuvers, orders and networks. Compute the learning gradient of networks with lists. | actions, game_state, terrain, units, NumPy, a C compiler |
| `replay` | Record frames of a `Game` and check them. | actions, simulator, terrain, units |
| `visualization` | Write a standalone HTML player from a recording. | replay |
| `training` | Define masked observations and two-player tasks. | Standard library |
| `erl` | Optional learning loop: PPO, evolution, opponents, checkpoints. | training, provenance, yaml_io, NumPy, PyTorch |
| `individual.policy` | The networks of one team, and how they are handed to the simulator. | simulator, units, erl.model, PyTorch |
| `individual.matches` | Play training and evaluation games, and return each unit's choices. | simulator, individual.policy, initialization, erl |
| `individual.learning` | The PPO update of networks with lists, with the gradient from `network.c`. | simulator, NumPy, PyTorch |
| `individual.opponents` | Fixed mixes of opponents, or only the best rules, with paired seeds. | erl |
| `individual.training`, `individual.experiment` | Update the networks, load profiles, run and resume. | all of the above |

## The simulator

`simulator.c` is compiled on first use with `cc`, `gcc` or `clang`, then kept in
`~/.cache/gmcs`. It has two versions: one for 32 units a team and maps of 64 × 64, and a slower one for 64
units a team and maps of 128 × 128. Python chooses the version from the size of the game. `network.c` is part of the same
library. Set `GMCS_NATIVE_CACHE` to use another folder. Python gives it plain
numbers and reads plain numbers back.

- `World` holds what never changes during a game: the map, the unit statistics and the
  lines of sight computed from them.
- `World.play` plays a whole game. Training uses it, because no Python runs between ticks.
- `Game` plays the same game one tick at a time. The replay recorder, the 3D viewer, the
  example and the tests use it. `decide` returns the action chosen by each unit's `Brain`,
  and `step` applies any legal actions.
- `Brain` names who decides for a unit: a scripted policy, or a network with its weights.

`Game.look(unit)` returns what one unit is allowed to know: visible cells, contacts,
sightings, legal moves, turns and targets. In C, every decision of a unit reads that same
view. Under centralized control, a decision reads the views of its own team, and nothing of the
other one.
Reading a game returns copies, so nothing outside can edit it.

Random draws are owned by the game: one stream for contested cells, and one per unit for
its decisions. Playing the same game twice gives the same result.

### How it is checked

| Check | File |
| --- | --- |
| Worked examples of each rule | `tests/test_simulator.py` |
| Worked examples of the scripted policies, maneuvers and orders | `tests/test_brains.py` |
| 16 whole games and 120 random crowds recorded by the former Python engine | `tests/test_reference_games.py` |
| Training choices recomputed with PyTorch: all of them, or the first 256 of each type with lists | `individual.matches`, at each generation |
| The gradient of networks with lists, compared with PyTorch | `tests/test_individual.py` |

Until 30 December 2026 the game existed twice, in Python and in C, and tests compared both.
Before the Python engine was removed, both played 715 more games, 147,968 ticks, and
84,294 ticks of random crowds on 330 maps without any difference. The Python engine is in
[commit `bd62768`](https://github.com/HThomasH/GMCS/tree/bd62768). A rule change now
needs an updated specification, an example in the tests and, if results change on purpose,
new reference games.

## Stage 11 learning boundary

The [ERL protocol](erl.md) specifies budgets, seeds and resume behavior.
The base package never imports the learner. The learner has no access to the
game: a task gives it encoded observations, masks and rewards.

Within `erl`, `__main__` wires the abstract benchmark to `experiment`.
`experiment` manages YAML, provenance and generation files. It invokes
`trainer`, which coordinates `evolution`, `opponents`, `fitness`,
`collection` and `ppo`. Fitness calls collection in evaluation mode.
Collection uses the model and PPO trajectory records. Evolution and
checkpoint loading use versioned population members. Population and PPO
depend on the actor-critic implementation. The import boundary tests check
the dependency order and preserve headless imports without PyTorch.

## Training on the game

`individual` connects the learner to the simulator. A generation plays its games in C, and
Python receives, for each unit and choice, the network's input, the legal choices, the one
taken, its probability and the rewards that followed. PPO then updates the networks in
PyTorch. For networks with lists (`policy_schema: 3`), C computes the same gradient faster and PyTorch only keeps the weights. Networks receive nothing else, and never see the state of the game.

The scripted policy a network starts from gives prior probabilities to its choices. They
are saved with each choice, so PPO never calls the rule again.

| Profile version | What the network chooses |
| --- | --- |
| 6, 8 | A short maneuver around the scripted policy. See [the training protocols](individual_tactical_ppo.md). |
| 9 | The action of each unit at every tick, for a team or for one unit alone. See [centralized control](centralized_control.md). |

Versions 1 to 5 used the Python engine and earlier rules. They can be run from
[commit `bd62768`](https://github.com/HThomasH/GMCS/tree/bd62768).

## Configuration and reproducibility

Schema version 1 takes positive integer row and column counts, a root seed in
`[0, 2**64)`, a positive replicate count and a nonempty ordered list of unique
execution modes. Schema version 2 replaces the row and column fields with square
terrain settings (`size`, `island_fraction`, `mountain_fraction`). Version 1
plans continue to load and preserve their trial seed assignments. Unknown keys
and duplicate YAML keys are errors. Version 2 also supports an optional
`time_step` in seconds with a default of 0.25.

For each zero-based replicate, the planner derives seeds using NumPy
`SeedSequence(root_seed, spawn_key=(stream_id, replicate))`. The two generated
32-bit words become one integer, low word first. Stream 0 belongs to the shared
scenario. Streams 1 and 2 belong to decentralized and centralized policies. These IDs are
fixed. Stream 3 belonged to a hierarchical mode, removed on 30 December 2026: plans
that list it are rejected, and the seeds of the other two modes are unchanged. Subsetting or reordering modes leaves
each surviving assignment reproducible. To use a seed, construct and retain a
`numpy.random.Generator(numpy.random.PCG64(seed))` for its owner.

Pairing establishes common scenario randomness. If policies later make different
moves, their trajectories and consumption of random draws can diverge. Before
running comparisons, decide which external events must remain paired. Record
the YAML, plan, commit, resolved package versions and runtime with each experiment.
Python integers preserve the full seed range. JSON consumers must read these
fields as 64-bit integers or arbitrary-precision integers.

## Terrain generation

The generator ranks interior cells by distance from the center, modified by
seeded angular variation. It selects cells in 180-degree pairs and includes the
center for odd sizes. It leaves a one-cell water border. A second ranking,
partly aligned with the coast, places a compact mountain area inside the island.
Every candidate goes through the same validator as a handcrafted map. The
generator tries up to 32 deterministic candidates, then raises a validation
error if none meets the constraints. This keeps runtime bounded and keeps the
requested counts fixed across retries.

## Game-state ownership

`GameState` holds one terrain map, one catalog of immutable statistics and one roster of
unit records. It checks a starting position before a game: known teams, valid cells, no
overlap, consistent health. During a game the simulator alone owns the state, and
`Game.units` returns copies.

## Playback

`ReplayRecorder` records a `Game` from tick zero to its end: the terrain once, then the
units, score, outcome and, for chosen units, what each one sees. The player reads the
frames in order, without playing the game again. It shows everything, so it is a tool for
spectators and analysis only.

## Design trade-offs

| Choice | Benefit | Cost |
| --- | --- | --- |
| One simulator, in C | Training is about 300 times faster and each rule is written once. | A C compiler is needed, and C is harder to read. |
| Tests describe rules through `Game` | They do not depend on how the simulator is written. | Internal steps are not tested one by one. |
| Strict versioned YAML | Misspelled fields fail before a run starts. | New fields need coordinated schema, example and test changes. |
| Stable seeds per role | Paired conditions survive changes in order. | Seed derivation is a versioned contract. |
| Optional learning package | The base package stays small and runs without PyTorch. | The learner needs an adapter to the game. |

## Open research questions

- Does centralized control beat independent units with the same training? See
  [the campaign](centralized_control.md).
- Which sample size and success rule will support that comparison?
- How would limited communication between units and their commander change it?

Record those decisions in the experiment protocol before reporting comparisons.
