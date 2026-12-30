# Architecture

The unit of comparison is a decision architecture operating on one replicate
of a common game. The package prepares those assignments, generates the terrain
and runs headless episodes from externally supplied joint actions. The pilot
runner dispatches baseline policies and records the resulting comparison.
A separate, optional learning layer trains individual units.

## Code and dependency direction

All modules live under `src/gmcs/`. An arrow in the table means that the module
on the left imports the one on the right. The package initializer has no imports.

| Module | Public boundary or responsibility | Current dependencies |
| --- | --- | --- |
| `yaml_io`, `provenance` | Read unique-key YAML and archive source and runtime versions, respectively. | PyYAML for YAML input, standard library |
| `config` | Loads versioned experiment settings and unit setup from YAML. | → terrain_generation, units, timing, yaml_io, standard library |
| `experiments` | `plan_trials(config) -> Iterator[Trial]` pairs settings and seeds. | → config, NumPy |
| `__main__` | Load a file and print one JSON object per trial. | → config, experiments |
| `runner` | Executes paired baseline trials, controls dispatch and archives settings, source and traces. | → actions, communication, config, evaluation, experiments, game_state, initialization, policies, provenance, reference_policies, scoring, session, state_io, terrain_generation, units, NumPy, standard library |
| `terrain` | `TerrainMap` owns the immutable grid, validates its topology and answers terrain passability queries. | NumPy, standard library |
| `terrain_generation` | `generate_map(seed, settings) -> TerrainMap` builds an island from supplied settings and randomness. | → terrain, NumPy, standard library |
| `units` | Immutable type specifications and mutable per-unit records. | → terrain, standard library |
| `game_state` | Owns the terrain, type catalog, teams and unit roster. Checks occupancy and integrity. | → terrain, units |
| `initialization` | Builds and validates the mirrored starting roster. | → game_state, terrain, units |
| `state_io` | Exports detached JSON-compatible snapshots and validates them on restoration. | → game_state, terrain, units |
| `timing` | Validates time steps and defines shared cooldown arithmetic. | Standard library |
| `actions`, `goals` | Define action and mask values and destination intents shared across control modes. | Standard library |
| `movement` | Plans grid geometry, checks individual eligibility, resolves joint proposals and builds the successor. | → actions, game_state, terrain, units, timing, NumPy |
| `perception` | Queries terrain line of sight, unit vision and visible unit IDs. | → game_state, terrain, units |
| `interactions` | Checks target eligibility, resolves joint attacks and determines the strongest incoming fire sector. | → actions, game_state, perception, timing, units |
| `engine` | Owns one headless episode, resolves joint actions and records tick events. | → actions, game_state, movement, interactions, outcomes, terrain, timing, units, NumPy |
| `scoring` | Derives surviving point totals and normalizes scores against the initial state. | → game_state, units |
| `outcomes` | Checks terminal conditions and determines the winner from integer point totals. | → game_state, scoring, units |
| `observations` | Defines the observation boundary and report values. | → actions, goals |
| `memory` | `ObservationMemory` stores a single observer's latest sightings. | → observations |
| `information` | Projects static and per-tick observations and feeds each unit's separate memory. | → actions, game_state, memory, observations, perception, units |
| `communication` | Defines immutable controller reports and instructions. | → goals, observations |
| `action_masks` | Projects tick-start rule eligibility into the unit's observable action space. | → actions, game_state, interactions, movement, observations, units |
| `session` | Owns the engine and projector, routes reports and instructions, and invokes policies. | → action_masks, actions, communication, engine, game_state, information, observations, policies, units, NumPy |
| `policies` | Defines goal, movement, target, action and team controller contracts. Composes unit decisions. | → actions, communication, goals, observations |
| `reference_policies` | Supplies random legal, stationary, and deterministic rule-based bundles plus a destination and ship patrol controller for baselines. | → actions, communication, goals, policies, reference_navigation, units |
| `tactical_policy` | Keeps private exploration, engagement and search goals for a scripted unit. | → actions, contact_policy, goals, movement, observations, perception, policies, reference_navigation, terrain, units, NumPy |
| `squad_policy` | Adds two movement rules to the unchanged tactical policy. | → actions, reference_navigation, tactical_policy, units |
| `reference_navigation` | Chooses staging and patrol cells and plans routes from public terrain and confirmed contacts. | → actions, goals, movement geometry, observations, policies, terrain, units |
| `rewards` | `Reward(previous, action, successor) -> signal` is the strategy contract. `ScoreDeltaReward` computes the default per-team signal. | → game_state, scoring |
| `training` | Defines masked observations, two-player episodes and task factories. | Standard library |
| `erl` | Optional integrated evolutionary reinforcement learning runner. | → training, policies, yaml_io, provenance, NumPy, PyTorch, standard library |
| `individual.encoding`, `individual.policy` | Encode a detached observation and sample a goal and a legal action, or a maneuver around a scripted base policy. | → actions, contact_policy, goals, individual.command, individual.maneuvers, observations, policies, squad_policy, tactical_policy, training, erl.model, erl.ppo, NumPy, PyTorch |
| `individual.native` | Plays matches with `native.c`, a compiled replica of the session, scripted policies and maneuver networks. Selected by `simulator: native`. | → actions, contact_policy, erl.collection, erl.ppo, individual.encoding, individual.maneuvers, individual.matches, individual.policy, information, initialization, reference_navigation, squad_policy, tactical_policy, units, individual.command, NumPy, PyTorch |
| `individual.command` | Decides every action of the units under one commander, from their reports and masks only. The match host builds a hive's commander from its own team through `GameSession.decide_controller`. | → actions, goals, observations, policies, reference_navigation, tactical_policy, training, units |
| `individual.maneuvers` | Turns a network's short movement choice into one legal step, using the unit's report. | → actions, policies, reference_navigation |
| `individual.matches` | Trusted host for side-paired game sessions, reference opponents, terrain protocols, contact metrics and trajectory collection. | → individual.encoding, individual.policy, actions, config, contact_policy, initialization, interactions, session, terrain, terrain_generation, units, reference_policies, rewards, scoring, tactical_policy, erl |
| `individual.opponents` | Build quota-controlled paired pilot opponent schedules. | → erl.collection, erl.opponents, NumPy |
| `individual.training`, `individual.experiment` | Batch fresh experience by type and component, configure the shared generation loop, export weights. | → individual.matches, individual.opponents, individual.policy, erl, config, terrain, yaml_io, PyTorch |
| `evaluation` | `collect_metrics(initial, final, events)` checks the trajectory and returns individual and team records. | → engine, game_state, interactions, movement, perception, scoring, units |
| `replay` | Records and validates versioned JSON frames from runner-supplied state snapshots and authorized reports. | → actions, game_state, goals, observations, outcomes, scoring, terrain, units |
| `visualization` | Generates a standalone HTML canvas player from recorded replay data. | → replay |

The callable signatures above describe invoking a component instance. Python
structural protocols let a function or object satisfy a contract without
inheriting a project class. Concrete schemas for state, perspectives, actions,
and rewards belong to the game specification.

An experiment runner can use `GameSession` to capture reports at reset and after
every successful tick. Reports contain immutable values. The session calls each
policy with a detached copy of its authorized report and the runner's NumPy
generator. The policy interface controls data access within the same Python
process. Executing untrusted policy code requires process isolation.

The runner supplies controller identities and a direct unit-to-controller
assignment. Assignments may cover a subset of a team, with at most one parent per
unit. Controller decisions are validated against those direct edges before
delivery. Goals and parameters take effect immediately and persist until
replacement or reset. Destroyed direct units remain in controller reports with
their lifecycle status and historical contacts. The session invokes decisions
only for active units and rejects terminal dispatch before policy calls or
instruction delivery.

For modular decisions the runner supplies a mapping from unit type to
`UnitPolicies`. All units of that type can share the same callable instances
and model parameters. Each policy call receives a detached report for one
unit, including the sightings read from that unit's own `ObservationMemory`.
The projector creates new memory instances on reset. A policy that needs
additional per-unit state must keep it separate from its shared parameters
and key it by episode and unit. Policy protocols also accept rule-based or
human callables.

An unassigned unit uses its `GoalSelector`. A controlled unit consumes the
latest instruction delivered by `TeamController`. The chosen goal and the
effective mask are passed to `MovementPolicy`, `TargetSelector` and
`ActionPolicy`. Movement and target selectors can abstain with `None`.
The action policy selects a proposed move, a proposed attack or idle.
The session returns the validated action to the runner for joint submission.
The same tick-start action mask constrains all policy routes. A controller
sees only its directly assigned units' reports. It can plan from pooled
information, but it can order only actions allowed by the acting unit's mask.
An enemy seen only by another unit is ineligible as an attack target. Trusted
scripted actions and engine replay use the engine's post-movement adjudication.

## Stage 11 learning boundary

The [ERL protocol](erl.md) specifies budgets, seeds and resume behavior.
The base package and the paired pilot never import the learner. The learner
uses the generic `Policy` callback with an encoded observation and an owned
generator. A future adapter must derive that encoding and the legal action
mask from the appropriate authorized decision input. The learner has no
access to GMCS state, rules or session internals.

Within `erl`, `__main__` wires the abstract benchmark to `experiment`.
`experiment` manages YAML, provenance and generation files. It invokes
`trainer`, which coordinates `evolution`, `opponents`, `fitness`,
`collection` and `ppo`. Fitness calls collection in evaluation mode.
Collection uses the model and PPO trajectory records. Evolution and
checkpoint loading use versioned population members. Population and PPO
depend on the actor-critic implementation. The import boundary tests check
the dependency order and preserve headless imports without PyTorch.

## Stage 12 individual learning boundary

The [individual policy experiment](individual.md) implements
`UnitPolicy.decide`. Both neural and reference bundles call `resolve_goal`
to choose between the local selector and a delivered assignment and to
apply movement restrictions. A session gives the bundle a detached
`UnitDecisionInput` and verifies the returned action against the original
mask. An execution call receives the effective goal and mask through the
same input contract in either mode.

The dependency direction is from the trusted game adapter into ERL.
The generic `generation_step` accepts opponent binding, learning and
fitness callbacks. `run_loop` accepts initialization, restoration and
generation callbacks. They preserve the Cue Duel interface while allowing
a candidate to contain a roster of models. Per-unit observations and
rollouts never enter the roster. A checkpoint factory rebuilds the model
structure from validated settings before loading tensor data. The strict
source digest changes with these edits. Use the archived prior source to
resume runs made before the refactor.

The version 2 individual-learning experiment is separate from the paired
architecture pilot below. Its trusted adapter loads the canonical handcrafted
map for training and selection fitness. Validation and test use procedural
32 x 32 terrain partitions and exclude the training terrain hash. Version 1
individual experiments retain their procedural training split. Map selection
stays in the trusted experiment and match layers, with no change to policy
observation access or game rules. See the [fixed-map protocol](individual.md#approved-fixed-map-experiment).

The approved pilot adds a separate experiment configuration and the
`rule_mix_v1` opponent schedule. The provisional fixed-map
configuration and version 1 protocol remain separate. See the
[pilot protocol](individual.md#approved-erl-pilot).

## Paired pilot protocol

`python -m gmcs.runner` reads a version 2 experiment YAML and unit catalog.
Each replicate generates one initial scenario, with unchanged team IDs,
rosters and positions across modes. Each selected mode runs once as team 0
and once as team 1. This swaps the roles of the treatment and the fixed
autonomous random-legal opponent on the same initial state. All action
proposals are collected before the joint step.

| Treatment mode | Decision actor and authorized input | Output and calls before each step |
| --- | --- | --- |
| Decentralized | Each active unit uses its own report, sightings and mask. | One unit call per active unit, selecting its own goal and a primary action. |
| Centralized | One controller has reports and masks of its direct units. The destination planner reserves cells across the team and its tactical evaluations use each unit's own report and mask. | One controller call producing all active units' primary actions. The controller stores goals internally and makes one tactical evaluation per active unit. |
| Hierarchical | One controller has reports of its direct units, and each subordinate acts from its own report, mask and latest goal. | One controller call delivering one goal instruction per active unit, then one action decision by each active unit. |

The opponent uses one autonomous call for each of its active units in
all conditions. Every active unit has one primary action slot per tick.
Unit calls count whole bundle decisions and exclude internal subcomponent
invocations. The two controlled modes share the goal planner and deterministic
rule-based tactics. Their action traces should agree within the same replicate
and team side, which checks dispatch parity. Decentralized units share the
same tactical components and choose staging cells individually. Hierarchical
execution delegates action selection locally, while the parent supplies the
goals. Downlinks are instantaneous, and the runner counts each delivered
instruction including repeats. Controller work and local work are reported
separately. The comparison does not fix a compute or communication budget.

Protocol version 1 uses separate PCG64 generators per decision actor and
one for the engine. With the planner's existing seeds, the runner takes
two words from `SeedSequence(root, spawn_key=key)` in low-word-first order.
The scenario seed is the root for engine key `(0,)` and opponent
key `(1, slot)`. The mode policy seed is the root for treatment unit
key `(2, slot)` and controller key `(3,)`. Each roster slot is the
unit's zero-based rank by starting ID within its team. Mirrored slots
retain their streams when sides swap. The scenario and opponent streams also
stay fixed when modes are reordered or subset. A shared stream at startup
does not force identical draws at later divergent states.

The pilot runs with no training and no held-out split. Its episode summaries
record terminal scores and draw status alongside contact, damage and activity.
For a comparative study, predefine held-out maps, compositions and opponents,
then report uncertainty for paired differences across replicates and both sides.
Record any new controller algorithm, cadence or budget as part of the treatment.

The manifest records both YAML inputs, the trial plan, runtime versions and
the SHA-256 of `source.zip`. The archive contains the running package's
Python sources and HTML asset, including untracked files, and available
project packaging files. Each episode stores the initial-state reference,
role routing, delivered instructions and actual submitted actions. The
episode summary links the replay result to a SHA-256 of the final state's
JSON with sorted keys, as emitted by Python's default `json.dumps` settings.
Step through the actions with `GameEngine` and the saved engine seed, time
step and limit to verify the digest.

The trusted runner can access step results and tick events for replay and
evaluation. It must preserve the previous state for reward calculation before
advancing the engine. Visualization can consume recorded outputs so disabling
it has no effect on a trial.

The stationary baseline holds and idles. The random baseline samples from the
effective mask, using the caller's generator. The deterministic baseline
attacks the first legal target by ID. It holds its firing position during
cooldown while an enemy remains in sight and in range. Otherwise it follows a
shortest terrain path to the goal or an adjacent cell if the goal is occupied.
Routing excludes currently observed occupied cells and uses the ordinary
terrain checks for diagonal movement. Unknown occupancy is resolved by the
engine. Goal selection uses each unit's own deployment cell as a stable side
reference. The controller reserves distinct passable destinations near the
farther start region's center. After a controlled ship reaches its destination,
the controller assigns the next reachable patrol waypoint, preferring coastal
water. The current instruction carries the waypoint across ticks.
These are experimental baselines and exercise the same interfaces as future
learned policies.

## Playback

The runner records frames from tick zero through termination. It can capture
at the decision boundary after controller assignments and record the last
state after the terminal step. The recorder stores the static terrain once,
then stores unit display data, assigned goals, score and outcome per frame.
The runner can request an overlay for selected units by including their
authorized reports. The player reads the frames directly in order and can
seek without running a policy, drawing random numbers or restoring a game
engine. It displays the latest known position of a historical contact with
its observation tick. The full-state view and aggregate status make this a
trusted analysis tool.

This display recording is a separate format from deterministic action
replay. Reproducing the original run still uses the initial state, engine
seed, time step, limit and actions.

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

`GameState` holds one terrain map, one catalog of immutable specifications and
one roster of mutable unit records. A unit's type selects its specification.
A unit's team ID determines its membership. Occupancy comes from the positions
of active units. Team records therefore only need team IDs, and inspection
queries need no synchronized copies of roster or occupancy data. Queries scan
the roster. Measure performance before adding an index.

Initialization and decoding both validate the full state. A caller that edits
several unit fields can validate the resulting state as one operation. Export
also validates before making a detached snapshot. Snapshot version 1 records the
terrain and one starting anchor, the type catalog, team IDs and the dynamic unit
records. The second anchor is recovered by rotation.

## Movement boundary

`plan_move` computes a destination, distance and heading from a cell and
direction. `validate_move` checks individual eligibility against a state.
`resolve_movement` consumes a joint proposal from any controller and returns
a validated successor with per-proposal outcomes. It builds occupancy from
the current active roster and changes positions only after selecting the entire
batch. The successor owns independent unit records in unit ID order.

The resolver uses the caller's RNG only for contention over a reachable vacancy.
It preserves discrete cell occupancy while allowing cycles and crossing diagonals
with distinct end cells. This model samples one movement decision per unit per
step, which bounds the rate at coarse time steps.

## Perception and interaction boundaries

Perception owns the grid ray and combines it with each observer's vision range
and heading. Interactions reuse that visibility result, then apply enemy
membership, lifecycle, interaction range and cooldown rules. An observation
adapter can use these queries when building the views authorized by the
experimental protocol. Policies or human controllers supply target IDs.

The interaction resolver copies the mutable roster and checks every proposal
against that one starting snapshot. It collects fixed damage in attacker ID
order before applying health and lifecycle updates. This lets two opponents
destroy each other in the same batch. It advances the attack cooldown clock.
Movement advances the movement cooldown clock. The episode engine schedules the
two phases.

## Episode engine

`GameEngine` accepts a validated starting state from either terrain source
and keeps its own copy of the mutable roster. Each step validates and normalizes
the joint action batch, resolves movement, then checks attacks against the
post-movement state. The engine publishes detached states and immutable tick
events with action outcomes, destruction and episode termination. An outer
caller can retain these outputs without affecting future ticks.

The engine owns a PCG64 stream for movement contests. Reset restores the
initial state and stream, so callers can replay the action history. Archive
the engine seed, initial state or its reproducible inputs, and the step duration
and limit together with the actions when exact episode replay matters. The
episode engine composes the rule resolvers directly and the experiment planner
continues to prepare trial assignments.

## Scoring, learning signals and metrics

The engine asks the outcome rules whether an episode has ended. The rules
compare exact surviving point totals from scoring and return a terminal outcome.
A runner initializes `EpisodeScoring` from the starting snapshot. It can derive
the normalized scores at any tick using that fixed baseline. The starting
snapshot also establishes which units had already been destroyed.

The runner calls its chosen reward strategy with a previous snapshot, the
applied action batch and the successor snapshot. Optimization losses belong
in the learner. Rewards and losses stay out of tick events and
decision reports.

Evaluation checks the initial and final snapshots against the episode's
consecutive tick events and their immutable transition boundaries.
Individual records track lifecycle, health, successful moves and attack hits.
Team records track roster counts and point values at both endpoints along with
team totals for moves and hits. Damage counts actual health lost, capped at
each target's remaining health. Activity counts active units each decision
tick and which of them idled. First enemy contact is the first snapshot,
including tick zero, where any active member can see an active opposing
unit. A partial run can use the current snapshot and the log through that
tick. The runner archives outcomes alongside these records. Training reward
strategies remain independent of descriptive metrics.

## Design trade-offs

| Choice | Benefit | Cost |
| --- | --- | --- |
| Small independent modules with generic protocols | Maintains information boundaries and permits joint or individual decisions. | Ownership and shape guarantees need concrete conformance tests once the game is specified. |
| NumPy core and an optional PyTorch extra | CPU-only planning works in scripts and notebooks with a small install. | The learner owns conversion between observations and tensors. |
| Strict versioned YAML | Misspelled fields fail before a trial is emitted. | New fields require coordinated schema, example and test changes. |
| Stable per-role seeds | Paired conditions survive changes to iteration order. | Seed derivation is a versioned contract and exact replay depends on the software environment. |
| Symmetric ranked terrain with whole-map validation | Preserves target coverage and enforces the same topology for both map sources. | Very small islands and high mountain densities can leave too little connected space for two starts. |
| Optional learning package behind public protocols | Keeps optimization independent of game transitions. | A task adapter must encode authorized views and decode discrete actions. |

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

## Optional individual action imitation

`individual.imitation` is an optional learning adapter above `individual.matches`,
`individual.encoding`, `individual.experiment` and the existing ERL checkpoint
and PPO layers. It obtains teacher observations through the same trusted match
collector and session as network policies. It does not reach into state from a
policy or alter engine transitions. `individual.experiment` owns restoration of
the versioned warm checkpoint, so the experiment layer does not depend on the
imitation command module. The two-tick integration tests cover this boundary.

The version 4 goal-free profile uses raw action masks and neutral goal features
for demonstrations, inference and fresh PPO experience. Its goal heads remain
frozen and unused. Historical goal-conditioned profiles retain their existing
interface. Demonstrations are action-supervision records, never PPO trajectories.
See [the imitation protocol](individual_imitation.md) for seed partitions,
checkpoint compatibility, paired evaluation and separate supervised/PPO budgets.

The engine, mask projection and replay validation share unit-type pivot
eligibility through `game_rules`, which depends only on the unit types.
Revision 11 excludes drone pivots before transition resolution and masks
their eight execution slots. Revision 11 uses the same replay display
format as revision 10 and includes its game rules revision in new recordings.

The version 4 revision 11 profile selects with `contact_mix_v2`, which
keeps the existing mixed rollout schedule and uses a separate, fixed
four-pair reference panel for fitness. Candidates and the retained champion
play the same fixtures, and the champion keeps its place on a score tie.
Independent validation and test remain outside promotion. `contact_mix_v3`,
available to version 5 profiles, repeats that rollout mix in blocks of four and
keeps the same fitness panel.

## Optional rule-initialized policies

In the version 5 `rule_residual` profile, `individual.policy` depends on
`contact_policy`. The scripted rule receives the same detached decision input as
the network and supplies prior action probabilities. The network learns a
correction to them. The prior is stored with each observation, so PPO replays the
same distribution without calling the rule or seeing game state. The rule never
depends on learning code. See [the profile](individual_rule_residual.md).

Profile versions 6 and 8 use `tactical_maneuvers` instead. The base policy, tactical or squad,
decides until the network picks a short maneuver, which `individual.maneuvers` turns into one
legal step. Version 8 also accepts frozen networks as opponents and `simulator: native`.
`individual.native` then plays training matches in C and returns the same trajectories as
`individual.matches`. The Python modules stay the reference: a rule change must be made in both,
and `tests/test_native.py` compares them. See [the profile](individual_tactical_ppo.md).

Profile version 9 uses `command`. One network chooses each unit's action at every tick, for the
whole team (`hive`) or for one unit at a time (`independent`). The hive's commander holds only the
detached reports and masks of its own team. See [the hive mind](hive_mind.md).
