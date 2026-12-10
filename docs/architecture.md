# Architecture

The unit of comparison is a decision architecture operating on one replicate
of a common game. The executable part of this release prepares those assignments.
The component contracts describe where a later simulation will obtain its state,
observations, actions and rewards.

## Code and dependency direction

All modules live under `src/gmcs/`. An arrow in the table means that the module
on the left imports the one on the right. The package initializer has no imports.

| Module | Public boundary or responsibility | Current dependencies |
| --- | --- | --- |
| `config` | `load_config(path) -> Config` reads a versioned YAML file into frozen game and experiment settings. | PyYAML, standard library |
| `experiments` | `plan_trials(config) -> Iterator[Trial]` pairs settings and seeds. | → config, NumPy |
| `__main__` | Load a file and print one JSON object per trial. | → config, experiments |
| `state` | `StateStore.current` reads authoritative state. `replace(state)` installs a successor. | Standard library |
| `rules` | `Rules(state, action, rng) -> successor` describes a transition. The action type may hold joint intents. | Standard library |
| `observations` | `Observer(state, perspective) -> observation` defines the information boundary for an individual or group. | Standard library |
| `policies` | `Policy(observation, rng) -> action` accepts the authorized view. | Standard library |
| `rewards` | `Reward(previous, action, successor) -> signal` permits individual or shared learning signals. | Standard library |
| `training` | Reserved for fitting policy parameters and owning training-only data and randomness. | None |
| `evaluation` | Reserved for measuring fixed policies on held-out scenarios. | None |
| `visualization` | Reserved for rendering recorded snapshots and metrics. | None |

The callable signatures above describe invoking a component instance. Python
structural protocols let a function or object satisfy a contract without
inheriting a project class. Concrete schemas for state, perspectives, actions,
and rewards belong to the game specification. No simulator is wired yet.

When gameplay is specified, an outer runner can compose these components. It
will read a state, build each authorized view, collect intents, and give the
rules the combined input and a caller-owned NumPy generator. It must preserve
the previous state for reward calculation before replacing it with the successor.
Only the runner needs to know every component. Visualization should consume
recorded outputs so disabling it has no effect on a trial.

## Configuration and reproducibility

Schema version 1 takes positive integer row and column counts, a root seed in
`[0, 2**64)`, a positive replicate count and a nonempty ordered list of unique
execution modes. Unknown keys and duplicate YAML keys are errors. The experiment
settings can change without altering the game settings.

For each zero-based replicate, the planner derives seeds using NumPy
`SeedSequence(root_seed, spawn_key=(stream_id, replicate))`. The two generated
32-bit words become one integer, low word first. Stream 0 belongs to the shared
scenario. Streams 1, 2 and 3 belong to decentralized, centralized and hierarchical
policies respectively. These IDs are fixed. Subsetting or reordering modes leaves
each surviving assignment reproducible. To use a seed, construct and retain a
`numpy.random.Generator(numpy.random.PCG64(seed))` for its owner.

Pairing establishes common scenario randomness. If policies later make different
moves, their trajectories and consumption of random draws can diverge. Before
running comparisons, decide which external events must remain paired. Record
the YAML, plan, commit, resolved package versions and runtime with each experiment.
Python integers preserve the full seed range. JSON consumers must read these
fields as 64-bit integers or arbitrary-precision integers.

## Design trade-offs

| Choice | Benefit | Cost |
| --- | --- | --- |
| Small independent modules with generic protocols | Maintains information boundaries and permits joint or individual decisions. | Ownership and shape guarantees need concrete conformance tests once the game is specified. |
| NumPy core and an optional PyTorch extra | CPU-only planning works in scripts and notebooks with a small install. | A future learner must own conversion between NumPy arrays and tensors. |
| Strict versioned YAML | Misspelled fields fail before a trial is emitted. | New fields require coordinated schema, example and test changes. |
| Stable per-role seeds | Paired conditions survive changes to iteration order. | Seed derivation is a versioned contract and exact replay depends on the software environment. |
| Flat package with deferred training, evaluation and visualization | Responsibilities are visible without committing to a framework. | A complete episode must wait for approved game semantics. |

## Open research questions

- Which observations and messages can each mode use, and what communication
  budget is comparable across modes?
- How should training organization vary independently of the execution mode?
- Which scenario split, sample size, uncertainty estimator and outcome metrics
  will support paired comparisons? Which metric measures coordination cost?
- Which compute and action budgets must be held fixed? How will a hierarchical
  controller's additional decisions count against them?

Record those decisions in the experiment protocol before reporting comparisons.
The [gameplay specification](game_specification.md) tracks the separate game decisions.
