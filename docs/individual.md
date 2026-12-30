# Stage 12 · Individual policies

> **History.** This experiment ran on the former Python engine. Its code, profiles and commands
> are in [commit `bd62768`](https://github.com/HThomasH/GMCS/tree/bd62768).

The [revision 10 pilot](individual_rev10.md) adds pivots and incoming fire
sectors through a separate experiment and policy schema.

The decentralized adapter runs the [Stage 11 population loop](erl.md) on
complete GMCS episodes with [revision 9](game_specification.md) rules.
The [diagnostic notebook](https://github.com/HThomasH/GMCS/blob/bd62768/notebooks/individual.ipynb) checks layout
separation, reloads six components and plots validation and test scores.
No centralized controller is trained or implemented here.

The [reward and loss audit](reward_loss_audit.md) explains the implemented
PPO objective, shared credit, immediate rewards versus future returns and
measured CPU/CUDA costs without changing the protocol.

## Running the version 1 pilot

Use Python 3.11+ with the learning and notebook extras installed. Run from
the checkout with a new output directory for each experiment.

```sh
python -m gmcs.individual configs/individual.yaml --output runs/individual-example
python -m gmcs.individual configs/individual.yaml --device cuda --output runs/individual-gpu
```

Use `--until 1` to stop after one generation and replace that flag with
`--resume` to finish. Keep the same device, software, code and input files.
The source digest changed with the ERL refactor. Use the archived earlier
source to resume older Stage 11 experiments.

## Approved fixed-map experiment

On 12 December 2026 the user approved **Les Trois Passes**, a 32 x 32 island
with two bays and two mountain chains interrupted by two offset passes of
width three. The canonical [version 1 map](../configs/les_trois_passes.yaml)
stores `rows` and the zero-based `start` anchor. A starts south at `(25, 15)`
and B north at `(5, 15)`. This map was previously a proposal. On the same date
the user also approved four tanks, two ships and two drones per side, with
120 ticks at 0.5 seconds per tick, giving a maximum of 60 seconds. Unit
statistics and game rules are unchanged.

The [version 2 learning experiment](https://github.com/HThomasH/GMCS/blob/bd62768/configs/individual_fixed.yaml) sets
`training_map: les_trois_passes.yaml` and `game_config: fixed_game.yaml`.
It uses that one fixed map for training rollouts and selection fitness.
Validation and test remain procedural 32 x 32 maps, separated by terrain
content hash and excluding the training map's hash. The existing version 1
[experiment](https://github.com/HThomasH/GMCS/blob/bd62768/configs/individual.yaml) keeps its procedural split protocol.

The fixed experiment references [units_fixed.yaml](https://github.com/HThomasH/GMCS/blob/bd62768/configs/units_fixed.yaml).
Its existing ERL budget remains provisional. Use a new output directory for
these experiments. Do not resume old checkpoints with incompatible composition,
network dimensions or duration. The approved campaign uses the separate
[pilot configuration](https://github.com/HThomasH/GMCS/blob/bd62768/configs/individual_pilot.yaml). A one-generation
check of the provisional configuration can be run separately.

```sh
python -m gmcs.individual configs/individual_fixed.yaml --until 1 --output runs/individual-fixed-smoke
```

The [army-sizing benchmark](army_sizing.md) measured 48 autonomous reference
matches on the approved map and informed the approved 4/2/2, 60-second choice.
The completed CPU neural startup diagnostic used unchanged initial
weights and found no score variation in eight self-play matches across two
compositions. All eight matches against the rule reference changed score and
were lost by the candidate. Keep rule opponents alongside self-play from the
start of a future pilot and compare multiple seeds. This diagnostic is not
learning evidence. The later pilot approval is recorded below. Its local
records are in `runs/army-sizing-neural/`.

The one-generation CPU integration run in `runs/les-trois-passes-check/`
used seed 42 and the provisional 2/1/1, 20-second smoke settings. It ran four
rollout and 12 fitness matches on the fixed map, with no score variation in
any of those 16 matches. Zero of 160 rollout ticks had nonzero reward. Six
additional validation matches used other maps. This establishes integration
only. No fixed-map learning improvement is demonstrated.

## Approved ERL pilot

The user approved this previously proposed 852-match protocol on 12 December
2026. It is separate from the provisional ERL budgets in `individual_fixed.yaml`.
The [pilot configuration](https://github.com/HThomasH/GMCS/blob/bd62768/configs/individual_pilot.yaml) selects
`opponent_schedule: rule_mix_v1` with CPU and one collection worker.

- Run three independent seeds 42, 43 and 44 for five generations each, with
  four candidates and one elite retained after generation one.
- Refine one candidate per generation with PPO, two epochs and four fresh
  paired rollout trials. Evaluate fitness on four paired trials shared by
  all candidates, with seeds distinct from gradient rollouts. Each pair runs
  both seats.
- For each set of four rollout or fitness pairs, schedule two rule-reference
  pairs, one current-population pair and one history pair. Substitute current
  when history is empty. The dedicated `rule_mix_v1` schedule guarantees
  these quotas rather than relying on weighted sampling.
- Validate on six pairs per generation and test on 12 pairs after the final
  generation, balanced across rule, random and stationary references. Keep
  procedural validation and test maps disjoint, excluding the fixed training
  map, with suites fixed per seed. Test results must never tune settings.

The approved budget is eight rollout matches, 32 fitness matches and 12
validation matches per generation, totaling 52. Five generations and 24 final
test matches give 284 matches per seed, 852 overall and at most 102,240 ticks.

The primary measure is the change in mean validation score from
generation one to generation five for each seed. Report exploratory progress
only if the mean change is positive and at least two of three seeds improve.
Report outcomes by opponent, nonzero reward frequency and compute cost.
This criterion makes no statistical significance claim. Reward remains team
score change. The completed results are recorded below.

The launcher was removed after use. To reproduce, check out commit 876b118.
Run it from the project root, once for each seed 42, 43 and 44. It uses one PyTorch thread and creates
`<output>/seed-42/inputs/` containing four self-contained YAML files, with the
selected seed in the game file and local references in the experiment file.
Results go to `<output>/seed-42/run/`. Existing seed directories are never
overwritten. Resume verifies the four input files byte for byte against the
current versioned inputs, followed by the runner's checkpoint compatibility
checks. Keep code, runtime, device and inputs unchanged for replay.

```sh
python scripts/run_individual_pilot.py --output runs/erl-pilot --seed 42 --until 1
python scripts/run_individual_pilot.py --output runs/erl-pilot --seed 42 --resume
python scripts/run_individual_pilot.py --output runs/erl-pilot --seed 43
python scripts/run_individual_pilot.py --output runs/erl-pilot --seed 44
```

## Completed pilot results

The campaign completed 852 matches, 102,107 ticks and 180 optimizer steps.
Local records are `runs/erl-pilot/summary.json` and `results.csv`. Three CPU
processes ran concurrently. About 30 minutes elapsed between the first and
last checkpoint saves, which is an approximate save interval rather than a
measured campaign runtime. Summed generation work across processes was
5,374.88 seconds. All 18 checkpoints were loaded and their fingerprints
verified, as were all 18 exported components.

| Seed | Validation G1 | Validation G5 | G5 minus G1 |
| --- | ---: | ---: | ---: |
| 42 | -0.072917 | -0.081597 | -0.008681 |
| 43 | -0.064236 | -0.079861 | -0.015625 |
| 44 | -0.072917 | -0.067708 | +0.005208 |
| Mean | -0.070023 | -0.076389 | -0.006366 |

Only one of three seeds improved and the mean change was negative. The
predeclared exploratory criterion failed. Mean validation changes against
rule, random and stationary were -0.015625, -0.003472 and 0 respectively.
PPO received nonzero reward on 341 of 14,358 rollout ticks (2.375%). Only
three of 15 generation winners were newly refined PPO candidates.

Terminal outcomes in the 120 PPO collection matches were 60 losses out of
60 against rule, and one win, 54 draws and five losses in the 60 against
current and history combined. These outcomes were checked from each trial's
`updates[0].scores`. They are distinct from rewarded-tick counts and do not
establish why learning failed to improve validation.

Final procedural-test mean score was -0.079282, with means -0.236111 against
rule, -0.001736 against random and 0 against stationary. Across 72 test
matches there were no wins, 48 draws and 24 losses. Rule accounted for 23
losses and one draw, random for one loss and 23 draws, and stationary for
24 draws. No rule, reward or setting was changed in response to these results.

## Post hoc fixed-map diagnostic

The recommendation for future experiments is to use one fixed map for all
four phases, keeping evaluation seeds separate and reversing seats, while
leaving generalization to later work. This is not enabled by default and
does not change the existing configuration. The completed pilot above retains
its original procedural held-out protocol. A separate post hoc diagnostic compared its
G1 and G5 champions on Les Trois Passes using inference only, with unchanged
weights and no optimization. It does not replace the original criterion or
become evidence of unseen-map generalization.

The completed diagnostic covered 144 matches and 17,280 ticks across the three pilot seeds, with
54 new paired-trial seeds, both seats, paired G1/G5 validation and G5 test.
The script was removed after use. To reproduce, check out commit 876b118 and run
once for each seed 42, 43 and 44 in the same diagnostic output root.

```sh
python scripts/evaluate_fixed_pilot.py --pilot runs/erl-pilot --output runs/fixed-eval --seed 42
```

Local records are `runs/fixed-eval/seed-42/evaluation.json`, with corresponding
files for seeds 43 and 44. Weights remained unchanged.

| Seed | Fixed-map validation G1 | G5 | G5 minus G1 |
| --- | ---: | ---: | ---: |
| 42 | -0.076389 | -0.072917 | +0.003472 |
| 43 | -0.079861 | -0.085069 | -0.005208 |
| 44 | -0.092014 | -0.060764 | +0.031250 |
| Mean | -0.082755 | -0.072917 | +0.009838 |

Two of three seeds improved, with most of the increase concentrated in seed
44. Against rule the validation mean changed from -0.251736 to -0.222222.
Random stayed at +0.003472 and stationary at 0. The final fixed-map test mean
was -0.076389, with no wins, 47 draws and 25 losses. Rule mean was -0.227431
with 24 losses out of 24, random mean was -0.001736 with 23 draws and one
loss, and stationary yielded 24 draws with mean 0.

In the fixed-map G5 test, candidates proposed at least one ATTACK in 0/24
matches against stationary, 4/24 against random and 24/24 against rule,
checked by `actions.get("attack", 0) > 0` per match. These are proposals,
not hits. A first-contact diagnostic on the single map is recommended next,
without assuming a causal explanation for this pattern.

These post hoc observations do not prove a learning gain, replace the original
failed criterion or establish generalization. No configuration change follows
from this diagnostic. Verification passed 390 tests and seven subtests, with
Ruff passing.

## Policy and information boundaries

An ERL candidate contains one module each for tanks, ships and drones.
Each module holds two separately initialized actor-critics. Each has one
tanh hidden layer, categorical logits and a scalar value output. This
keeps the historical version 1 pilot at 20,850 parameters per roster.
Sharing reduces the number of models. Separate networks let the experiment freeze or replace a selector
without changing execution. Small feed-forward layers avoid recurrent
training buffers while using the existing sighting memory.

The table describes version 1 only, with four opponent slots and 106 encoded
features. The approved version 2 composition has eight opponent slots and
146 encoded features. Its execution input has 149 features, with 19 goal
logits and 17 execution logits. At the same hidden widths (24 for goals and
32 for execution), a version 2 roster has 28,266 parameters. Composition
changes therefore affect model dimensions as well as the simulated army.

| Component | Representation | Version 1 pilot size |
| --- | --- | ---: |
| Encoder | Own location, health fraction, heading, cooldowns, initial opponent counts, eight neighboring cells and four opponent slots | 106 features |
| Goal | HOLD, eight neighbors, two public start anchors and up to four sighting positions | 24 hidden units, 15 logits |
| Execution | Encoded view plus GOTO flag and relative destination to idle, eight directions or one current legal target | 32 hidden units, 13 logits |

The encoder compresses public terrain to local terrain, bounds, visibility,
observed occupancy and legal movement, plus start anchors in the goal menu.
It discards long-range terrain detail and individual ally features outside
that neighborhood. Enemy slots include known and current flags, age,
relative position, bounded health, type indicators and attack eligibility.
Slots are sorted by observed ID. Unknown slots contain no invented location.
Historical contacts can supply destinations but never enable attacks. New
sightings can change slot order. Capacity follows the symmetric starting
composition. Different capacities require compatible network dimensions.

Each match creates a GameSession, one policy instance and one PCG64 stream
per unit. The projector owns per-unit sighting histories and clears them
on reset. The agent stores only its latest samples for collection and
clears them before the next decision. Models carry no observations, goals
or hidden states between calls. The trusted host alone sees game state,
scores and rewards. The policy modules cannot import match or session
internals under the dependency tests. As elsewhere in GMCS, the Python
interface assumes trusted code.

The selector runs every autonomous decision. The shared `resolve_goal`
route bypasses it for an assigned unit and uses the latest instruction or
HOLD. External GOTO can target any in-bounds cell. The executor always uses
the same input and action mapping. HOLD and reached destinations suppress
movement. The effective tick-start mask excludes illegal moves and targets.
The engine still resolves contention and post-movement interactions.

## Training protocol

[Individual settings](https://github.com/HThomasH/GMCS/blob/bd62768/configs/individual.yaml) reference the existing
[unit catalog](../configs/units.yaml) and a [version 2 scenario](https://github.com/HThomasH/GMCS/blob/bd62768/configs/individual_game.yaml).
The game YAML supplies procedural terrain settings, time step and root seed.
Version 2 additionally supplies its fixed training map as described above. The paired
architecture pilot's modes and replicate list are unused. ERL budgets
control repetition for one decentralized population.

- Set `goal_hidden` and `erl.hidden` for the goal and execution widths.
  `train_goals`, `train_execution` and `train_types` control optimization.
  Frozen components have identical initial parameters across candidates.
  Mutation and PPO skip them. Freezing preserves the initialized behavior.
  External assignments bypass the selector.
- ERL retains its selection, mutation, shared opponent schedules, history
  and generation checkpoints. Each unit contributes its own trajectory to
  each enabled head. Batches combine only matching type, component, version
  and weight fingerprint. Both heads optimize conditional decisions from
  the same fresh rollout. Evaluation retains no training trajectories.
- `ScoreDeltaReward` runs once per team transition. Both decisions receive
  that team reward. It is counted once for reporting. With the historical
  version 1 pilot's discount of 1, each earlier action receives the remaining team score
  changes, even after the acting unit is destroyed. No actions are sampled
  after destruction. Every match checks the undiscounted team sum against
  the score change. Fitness is the normalized terminal score.
- Each trial runs twice, once per seat. Map, engine seed and role-specific
  policy streams stay paired across candidates. Different map seeds can
  yield the same terrain. In version 1, take SHA-256 of row-major terrain bytes as an
  integer modulo five. Buckets 0–2 are training, 3 is validation and 4 is
  test. The first map seed is the trial seed. Retry k uses one uint64 from
  SeedSequence with child key (0, k). Failure after 128 attempts raises an
  error. Repeats within a split remain possible. Metrics record actual map
  seeds and hashes in trial order, with two scores per map in seat order.
- Opponents include frozen current and historical rosters plus existing
  random-legal, rule-based and stationary policies. Held-out suites cycle
  through the fixed references. Validation and test scores have no role in
  selection.

Generation checkpoints contain all ranked rosters and history. Six files
export the champion's components. For example, restore one executor from a
trusted run as follows.

```python
from pathlib import Path
from gmcs.individual.experiment import load, restore_head
from gmcs.individual.policy import Roster

experiment = load(Path("configs/individual.yaml"))
roster = Roster(experiment.architecture, seed=10, frozen_seed=experiment.settings.seed)
path = Path("runs/individual-example/tank-execution.pt")
restore_head(path, roster.types["tank"], "execution")
tank = roster.agent("tank", unit_id=0)
```

For external goals, assign the unit to an existing session communication
edge, deliver an Instruction and pass this unit's agent to
`session.decide_unit_action`. Load the corresponding goal component too
to recover the champion's autonomous decisions.

## Historical version 1 measured behavior and limitations

An initial 8 × 8 trial exposed identical grids across different seed streams.
Those scores were discarded. Content partitioning and a 10 × 10 pilot gave
12 distinct training layouts, three validation layouts and three test
layouts without overlap. The generator and game rules are unchanged.

Seed 42 deployed two tanks, one ship and one drone per side with half-second
ticks and a 40-tick limit. Three candidates ran for three generations with
one refinement per generation. Each device ran 72 matches, 2,880 ticks
and 36 head-specific Adam steps. Both devices returned the following scores.

| Generation | Selected version | Validation mean | Rollout ticks with nonzero reward |
| --- | --- | ---: | ---: |
| 1 | init-1 | −0.1181 | 4 / 160 |
| 2 | gen-2-1 | −0.0903 | 2 / 160 |
| 3 | gen-3-1 | −0.1319 | 8 / 160 |

The final test mean was **−0.0556** over six matches. Means against
random-legal, rule-based and stationary opponents were −0.0417, −0.1250
and 0.0000. The final roster submitted 545 moves, 335 idles and 23 attacks.
These counts describe proposals. Four matches ended in draws and two in losses.

PPO updated all six components. Each tank head received 902 decisions, each
ship head 477 and each drone head 415. No PPO-refined candidate ranked
first. The exported champion descended from the evolutionary branch. Only
14 of 480 rollout ticks changed the score. The second generation also had
a tie resolved by version ordering. The pilot demonstrates no sustained
improvement. One layout per reference confounds opponent and map effects.
A larger study needs multiple seeds and more paired layouts per opponent.

| Device | Generation work | Peak process working set | Peak PyTorch CUDA allocation |
| --- | ---: | ---: | ---: |
| CPU | 40.54 s | 603.5 MiB | — |
| GeForce GTX 1660 Ti | 72.17 s | 1,303.3 MiB | 18.2 MiB |

These are single runs on Windows with Python 3.14 and PyTorch 2.11.0+cu128.
Times exclude imports and checkpoint I/O. Working sets include the runtime.
CUDA allocation excludes driver and context allocations. Other work ran on
the machine. Small per-unit forward passes and transfers to the host make
GPU execution expensive at this scale. The notebook ran locally. Colab
hardware was not measured.
