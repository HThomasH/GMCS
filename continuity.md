# GMCS continuity

Last updated: 30 December 2026. Read this file when resuming work and update it
as decisions, results, blockers and next steps change. Documentation and code
are in English. Follow [AGENTS.md](AGENTS.md) for collaboration rules.

The current work is in [the last section](#reinforcement-learning-on-the-tactical-policy-current-direction).
The sections before it are the history of earlier experiments. Their "next" steps are closed.

## Implemented and authoritative

- [The simulator](docs/architecture.md#the-simulator), written in C, is the only version of the
  game since 30 December 2026 (user decision). It plays revision 11 of
  [the game specification](docs/game_specification.md). The former Python engine, its rules
  revisions, scripts and profile versions 1 to 5 are in
  [commit `bd62768`](https://github.com/HThomasH/GMCS/tree/bd62768).
- State, observations, policies, rewards, learning and rendering have separate
  owners: see [architecture](docs/architecture.md). A unit decides from its own view only.
- Centralized control (`hive` in the code) and its independent counterpart are implemented and piloted, without a full
  training campaign yet.
- Preserve the current rules and experiment protocol unless a change is explicitly
  approved and documented. Existing working-tree changes and untracked files
  represent substantial ongoing work. Preserve them. Generated runs and
  checkpoints are ignored by Git.

## Stage 11: ERL mechanics

[Stage 11](docs/erl.md) trains a single population on Cue Duel, not GMCS units
or a controller. Evolution and fresh-rollout PPO share selection schedules.
Validation and test do not affect selection. Checkpoints archive configuration,
source and runtime details and support checked resumption.

The recorded seed-42 run used eight generations, 704 episodes, 5,632 steps and
64 Adam steps. Both CPU and GTX 1660 Ti selected `gen-6-0`: 98.07% cue accuracy,
test fitness +0.4629. Generation work was 4.41 s CPU versus 11.67 s GPU.
This verifies learning mechanics on a small benchmark, not strategic self-play.

## Stage 12: individual policies and latest corrected experiment

[Stage 12](docs/individual.md) adapts ERL to complete GMCS episodes. Tanks,
ships and drones each have separate goal and execution actor-critics: six
components, 20,850 parameters per roster in the historical version 1 pilot.
Version 2 uses eight opponent slots, 146 encoded features, 149 execution
inputs, 19 goal logits, 17 execution logits and 28,266 parameters per roster.
Units act independently
from their own reports. Assigned goals bypass the selector. PPO and mutation
respect frozen components. Reward is team score change. Fitness is terminal
normalized score. Trials pair both seats.

The initial 8 x 8 results were discarded because different seeds produced
identical layouts. The corrected 10 x 10 pilot partitions terrain by content
hash: 12 distinct training layouts, three validation and three test layouts,
without cross-split overlap. This remains the version 1 protocol.

Seed 42 used two tanks, one ship and one drone per side, 0.5-second ticks and
40 ticks per match. Three candidates, three generations and one refinement per
generation. Each device ran 72 matches, 2,880 ticks and 36 head-specific Adam
steps. CPU and CUDA produced the same scores:

| Generation | Selected version | Validation mean | Reward-changing rollout ticks |
| --- | --- | ---: | ---: |
| 1 | init-1 | -0.1181 | 4 / 160 |
| 2 | gen-2-1 | -0.0903 | 2 / 160 |
| 3 | gen-3-1 | -0.1319 | 8 / 160 |

Final test mean: -0.0556 over six matches (four draws, two losses). Means against
random-legal, rule-based and stationary references: -0.0417, -0.1250, 0.0000.
The champion proposed 545 moves, 335 idles and 23 attacks. All six components
received PPO updates, but no PPO-refined candidate ranked first. The exported
champion came from evolution. Only 14 / 480 rollout ticks changed score. There
is no sustained improvement demonstrated. One layout per reference confounds
opponent and map effects. These are single-seed pilots without uncertainty estimates.

Generation work: CPU 40.54 s, GTX 1660 Ti 72.17 s. Peak process memory:
603.5 / 1,303.3 MiB. Peak PyTorch CUDA allocation 18.2 MiB. Measurements used
Windows, Python 3.14 and PyTorch 2.11.0+cu128. Imports and checkpoint I/O were
excluded. Small individual decisions make GPU transfers expensive. Colab was
not measured. See local ignored outputs `runs/stage12-cpu/` and
`runs/stage12-cuda/`, [configuration](https://github.com/HThomasH/GMCS/blob/bd62768/configs/individual.yaml),
[scenario](https://github.com/HThomasH/GMCS/blob/bd62768/configs/individual_game.yaml), [units](configs/units.yaml),
[implementation](src/gmcs/individual/) and [notebook](https://github.com/HThomasH/GMCS/blob/bd62768/notebooks/individual.ipynb).

## Fixed map approved: 12 December 2026

The user approved **Les Trois Passes** and continued discussion of army sizing
and duration on 12 December 2026. The map was previously a proposal awaiting
validation. It is now approved. The user subsequently approved four tanks,
two ships and two drones per side, 120 ticks at 0.5 seconds per tick and a
maximum of 60 seconds. Unit statistics and game rules are unchanged.

The canonical [version 1 map](configs/les_trois_passes.yaml) stores `rows` and
`start`, replacing the duplicate ASCII grid previously archived here. It is a
32 x 32 island with two bays and two mountain chains interrupted by two offset
passes, each three cells wide. A starts south at `(25, 15)` and B north at
`(5, 15)`, using zero-based `(row, column)` anchors.

The map contains 428 LAND, 536 WATER and 60 MOUNTAIN cells with 180-degree
rotational symmetry. TerrainMap validation passed. Minimum terrain-only
distances between deployment squares are 19 through the center and 24.90 via
either side, using diagonal movement costs. These are geometry checks, not
learning results. The ignored preview remains `runs/map-proposal/map.png`.

The new [version 2 learning experiment](https://github.com/HThomasH/GMCS/blob/bd62768/configs/individual_fixed.yaml) uses
`training_map: les_trois_passes.yaml` and `game_config: fixed_game.yaml`.
Training rollouts and selection fitness share this one fixed map. Validation
and test remain procedural 32 x 32 maps separated by terrain hash and excluding
the fixed training map's hash. Version 1 is unchanged. See the
[protocol](docs/individual.md#approved-fixed-map-experiment).

The fixed experiment now references `configs/units_fixed.yaml` with approved
4/2/2 composition and a 120-tick limit. Version 1 remains intact. The old
2/1/1, 40-tick smoke is historical. ERL settings remain provisional. Use a
new output directory and do not resume incompatible earlier checkpoints.
The separate 852-match ERL pilot is now approved. The completed results are recorded below.

## Army-sizing evidence and approved settings

See [the benchmark report](docs/army_sizing.md) for definitions, limitations,
reproduction command and paths `runs/army-sizing/summary.csv` and `plan.json`.
The reference-only campaign ran 48 matches in 94.18 seconds of wall time with
three workers, using seeds 11/22/33 and rule/rule, random/random and both mixed
seats. Each composition had 12 matches with four prefixes of the same games.

| Tanks/ships/drones per side | Score-changing ticks at 20/40/60/80 seconds |
| --- | --- |
| 2/1/1 | 5 / 13 / 14 / 19 |
| 3/2/1 | 6 / 21 / 26 / 27 |
| 4/2/2 | 17 / 41 / 45 / 47 |
| 5/3/2 | 34 / 67 / 72 / 74 |

At 60 seconds those compositions had 6/6/7/7 matches with score changes,
9/9/10/9 with destruction and 6/9/9/9 with hits from all three types, out of
12 each. Blocked movement proposals were 0.7/4.9/7.9/9.0%. Summed worker
times across 12 prefixes were 27.4/42.8/71.9/90.1 seconds, not wall time.
With 4/2/2 the three rule/rule matches mutually eliminated at tick 54 with
zero reward. Mixed matches supplied 44/45 score-changing ticks. Only 1/12
matches visited a lateral tank mask and 1/12 a ship bay mask. These proxies
do not establish full route use. Small sample size, changing proportions and
reference-policy dependence prevent learning claims.

The one-generation seed-42 CPU integration in `runs/les-trois-passes-check/`
used 2/1/1 and 20 seconds. Its four rollout and 12 fitness matches on the
fixed map all had no score variation. Rollouts had 0/160 rewarded ticks.
Six additional validation matches used other maps. This is an integration
check, not evidence of learning.

The neural startup diagnostic is complete in `runs/army-sizing-neural/`, with
`diagnostic.py`, `parameters.json`, `results.json` and `summary.json`. It used
Stage 12 CPU with one thread, initialization seed 42, rollout seeds 11/22,
both seats and 120 ticks. `init-0` faced `init-1` or rule. No learning occurred
and weights were unchanged. For 4/2/2, eight matches took 40.72 seconds with
5/20/21 reward-changing ticks at 20/40/60 seconds and 50 candidate ATTACK
proposals, one in self-play. For 5/3/2 the values were 51.01 seconds,
12/25/28 ticks and 58 ATTACK proposals, four in self-play. All eight self-play
matches had no score variation. All eight versus rule changed score and
were lost by `init-0`. Capacity changes with army size and this is a small
startup diagnostic, not learning evidence.

The user approved **4 tanks, 2 ships and 2 drones per side, 60 seconds
(120 ticks)** on 12 December 2026. Keep rule opponents from the start of the
future pilot alongside self-play and compare multiple seeds. Rules are
unchanged. Verification after the approved configuration update passed 332
tests and seven subtests, Ruff, package build and the headless example.
Two verification matches replayed `configs/individual_fixed.yaml` with model
seed 42, `init-0` versus rule, trial seed 11 and both seats, without
optimization. Each deployed 16 units with 24 initial points per team. Both
matched the earlier 4/2/2 diagnostic exactly for map hash, scores, action
totals and all 120 per-tick rewards in each match.

## Approved ERL pilot

See [the approved protocol](docs/individual.md#approved-erl-pilot).
Three independent seeds 42/43/44 run five generations with four
candidates and one elite after generation one. PPO refines one candidate
per generation for two epochs on four fresh seat-paired trials. Fitness
uses four common seat-paired trials per candidate, independent of rollout
seeds. Each four-pair rollout or fitness schedule contains two rule,
one current and one history pair, substituting current for empty history.
The dedicated `rule_mix_v1` schedule enforces these quotas.

Validation uses six pairs per generation and final test 12 pairs,
balanced across rule/random/stationary. Procedural held-out maps are
disjoint and fixed per seed. The budget is 52 matches per generation
plus 24 final test matches, 284 per seed, 852 overall and 102,240 ticks maximum.
The primary measure is validation mean G5 minus G1 per seed, with
exploratory progress only if the average change is positive and at least two
of three seeds improve. Report by opponent, nonzero reward frequency and cost.
Never tune using test results or claim statistical significance from this
criterion. Reward is unchanged. The user approved this previously proposed
pilot on 12 December 2026. The completed results are recorded below.

The pilot is configured separately in `configs/individual_pilot.yaml`.
`scripts/run_individual_pilot.py --output runs/erl-pilot --seed 42 --until 1`
creates four standalone YAML snapshots in `seed-42/inputs/` and runs in
`seed-42/run/`. Use `--resume` with the same output path to continue. Repeat
for seeds 43 and 44. The launcher fixes PyTorch threads to one, refuses to
overwrite seed directories and checks identical inputs before resuming.
Old incompatible checkpoints must not be reused.

The three seed processes have completed. Outputs are
`runs/erl-pilot/seed-42/run/`, `runs/erl-pilot/seed-43/run/` and
`runs/erl-pilot/seed-44/run/`. If interrupted, resume each affected seed with
`python scripts/run_individual_pilot.py --output runs/erl-pilot --seed 42 --resume`,
substituting 43 or 44 as appropriate and preserving code, runtime and inputs.
Preflight verified 30 schedules and 120 distinct training pair seeds, plus
18 unique validation layouts and 36 unique test layouts. Held-out layouts
are mutually disjoint and exclude the fixed training map. Completed results and the next diagnostic are recorded below.

## Completed pilot and post hoc diagnostic

The approved pilot completed 852 matches, 102,107 ticks and 180 optimizer
steps. Validation G1 to G5 was -0.072917 to -0.081597 for seed 42,
-0.064236 to -0.079861 for 43 and -0.072917 to -0.067708 for 44.
The mean changed from -0.070023 to -0.076389, a decline of -0.006366.
Only one seed improved. The predeclared exploratory progress criterion failed.
PPO had 341/14,358 rewarded rollout ticks (2.375%) and supplied three newly
refined champions out of 15 generation winners.

The 120 PPO collection matches ended in 60/60 losses against rule and one
win, 54 draws and five losses across 60 against current/history combined.
These are terminal results checked from per-trial `updates[0].scores`, not
rewarded-tick counts, and do not establish a causal explanation.

Final procedural-test mean was -0.079282, with rule/random/stationary means
-0.236111/-0.001736/0. Outcomes were zero wins, 48 draws and 24 losses.
Rule caused 23 losses and one draw, random one loss and 23 draws, stationary
24 draws. Three CPU processes ran concurrently, with about 30 minutes between
first and last checkpoint saves and 5,374.88 seconds of summed generation
work. The save interval is not a measured campaign runtime. All 18 checkpoints
and 18 component exports were loaded and fingerprints verified. Local records
are `runs/erl-pilot/summary.json` and `runs/erl-pilot/results.csv`. Rules,
rewards and settings remain unchanged.

The recommendation for the next experiments is one fixed map for all four
phases, separate evaluation seeds and reversed seats, leaving generalization
for later. This is not enabled by default and is not an approved change to
the existing configuration. The completed pilot's procedural held-out protocol
and failed criterion remain intact. A separate POST HOC inference-only
diagnostic on Les Trois Passes is complete. It compared G1 and G5 on paired
validation trials and tested G5, with 144 matches, 17,280 ticks, 54 new
paired-trial seeds, both seats and unchanged weights. Reproduction command
`python scripts/evaluate_fixed_pilot.py --pilot runs/erl-pilot --output runs/fixed-eval --seed 42`
and repeat for seeds 43 and 44. Records are
`runs/fixed-eval/seed-{42,43,44}/evaluation.json`.

Fixed-map validation G1 to G5 was -0.076389 to -0.072917 for seed 42
(+0.003472), -0.079861 to -0.085069 for 43 (-0.005208), and -0.092014 to
-0.060764 for 44 (+0.031250). The mean was -0.082755 to -0.072917
(+0.009838). Two of three seeds improved, but the increase is concentrated
in seed 44. Against rule the mean changed from -0.251736 to -0.222222.
Random stayed at +0.003472 and stationary at 0.

Fixed-map G5 test mean was -0.076389, with zero wins, 47 draws and 25 losses.
Rule mean was -0.227431 with 24/24 losses, random -0.001736 with 23 draws
and one loss, stationary 0 with 24 draws. This post hoc diagnostic proves no
learning gain, does not replace the original failed criterion and changes no
settings. Verification passed 390 tests and seven subtests, with Ruff passing.
Candidates proposed at least one ATTACK in 0/24 fixed-test G5 matches against
stationary, 4/24 against random and 24/24 against rule, checked using
`actions.get("attack", 0) > 0` per match. These are proposals, not hits.
Next step is discussing future single-map experiments and a first-contact
diagnostic, without assuming causality from these observations.

## Reward and loss audit

[The audit](docs/reward_loss_audit.md) records current score-delta rewards,
gamma-1 telescoping returns, independent goal/execution PPO losses and the
0.5 critic coefficient. All 90 pilot head reports satisfy the weighted loss
identity. In 144 fixed-map inference matches, reward sums match score changes
within 1e-12, 94 matches have no reward, 274/17,280 team ticks have immediate
reward and 4,073/17,280 have nonzero future return. These diagnostics do not
establish causality. Fourteen analytical PPO tests and targeted Ruff pass.

`runs/device-audit/results.json` contains actual device measurements. CPU
single-observation CPU-I/O latency is 0.130 ms versus CUDA 0.676 ms. CUDA is
faster only at batch 4096 with resident tensors among measured cases. Complete
PPO refinement median is 0.228 s CPU versus 0.279 s CUDA. No device, reward,
loss coefficient, setting or archived weight was changed.

The real seed-42 G1 audit in `runs/ppo-audit/audit.json` is complete. Eight
matches produced 960 ticks and 19 immediate rewarded ticks. Independent
returns and losses reproduce the exact PPO candidate fingerprint. All six
critic MSEs were worse than a zero predictor before and after two optimizer
steps. Initial encoder gradient norms from the weighted critic loss were
10.2–44.3 times actor norms, not proportions of Adam updates. Tank/goal had
43.6% sampled ratios outside clip and KL 0.02346 after two steps, which is
not itself a PPO error. See the audit document for the six-head MSE table.

The initialization diagnostic in `runs/critic-init/summary.json` held actors,
hidden inputs and targets fixed while drawing 4,096 Xavier final value layers
per head, 24,576 total. Zero of 4,096 per head beat the zero predictor.
CUDA accelerated these large batches by 6.79–9.79 times. Summed medians were
105.83 ms CPU (one thread) versus 13.20 ms CUDA including transfers and
statistics, excluding startup and matrix generation. Paired collection was
11.81 s CPU versus 13.42 s CUDA with identical scores, action counts and
rewards. The PPO timing comparison used three repetitions.

Reproduce with `scripts/audit_individual_ppo.py` and
`scripts/critic_initialization.py` as documented in the audit. Matching pilot
source is required. The next proposal is a paired single-map ablation that
zeros only the final value layer while keeping actor parameters unchanged.
No setting changed and no new training was launched. No gameplay gain or
causal explanation follows from these diagnostic results.
Full verification passed 418 tests and seven subtests, with Ruff passing.

## User-requested training pause

The user requested a training pause on 12 December 2026. The prior 852-match
pilot is complete, and G5 checkpoints remain intact for all seeds. Preparation
of the follow-up zero-critic probe was interrupted, with no verified result.
Keep training and optimization probes paused until the user requests resumption.

## Revision 10 decisions and evaluation

The user approved two additions to the fictional game on 12 December 2026.
A primary pivot action sets one of eight compass headings in place. A unit
may fire from that heading on the following tick if it survives and its
normal attack checks pass. A surviving unit's next report gives the sector
of the individually strongest positive-damage hit. This hint lasts one
decision tick and does not create visibility or attack eligibility. The
[game specification](docs/game_specification.md#revision-10) defines both
rules, including simultaneous fire and equal hit strengths. The user
authorized Terra to implement these two features under the principal agent's
supervision.

The approved separate fixed-map experiment uses Les Trois Passes, a maximum
of 360 half-second ticks and the existing elimination and surviving-value
outcome rules. It deploys four tanks, two ships and two drones per side.
The new unit catalog sets tank health, damage, shot interval and range to
90, 45, 4.5 seconds and 3 cells. The ship values are 200, 20, 3 seconds
and 4 cells. The drone values are 45, 12, 1 second and 3 cells. Point
costs, vision and movement match the prior catalog. The older 120-tick
experiment retains its configuration and revision 9 semantics.

The evaluation compares behavior on Les Trois Passes and checks three
controlled, equal-budget matchup hypotheses. Ships should prevail over
tanks on the coast, tanks over drones in open passages and converging
drones over ships. These are evaluation hypotheses. The accepted MVP
sequence then compares a random-walk baseline with priority for legal
shots and diagnoses first contact on the fixed map. A later comparison
adds or removes the positions of currently visible allies from policy
inputs. The pause on long training remains in effect.

The side-thread publication advanced GitHub main to
`996f9647bc000c6512eb02161c7fd70bc3c6aeff`, retaining both remote README
commits. Verification passed 418 tests, seven subtests and Ruff. The local
branch was left in place.

The revision 10 engine, report, mask and replay changes are integrated.
Compatibility checks reproduced 12 archived action traces and two archived
120-tick policy runs without optimization. The [behavior evaluation](docs/revision10_evaluation.md)
pairs revision 9 and revision 10 under the new 360-tick scenario with the same
catalog and deployment. The 12-match comparison is complete under
`runs/revision10-evaluation/`. Evaluation outputs include per-match metrics,
action traces and replay viewers for the first seed. All four saved action
traces reproduce through the engine. Mean score changed from −0.041667 to
+0.024306 across six pairs. Three pairs improved, one tied and two worsened.
Both conditions won three matches. Treatment units received 119 cues, pivoted
38 times and hit with all 13 attacks submitted immediately after a pivot.
First visibility matched across the pairs.

The 36-case controlled matchup evaluation in `runs/rev10-matchups/results.json`
used equal points within each pairing and all three seeds, both camps and
both map orientations. The coastal ships lost all 12 trials to tanks.
Tanks in the open passage won all 12 against drones and converging drones
won all 12 against ships. This records the results for the tested layouts
and policies. The new catalog is still the approved one. Training is paused.

Verification passed 447 tests and seven subtests, Ruff, source and wheel
builds, and the headless README example.

## Contact policy comparison and next steps

The requested rule-policy comparison and seed-42 standalone replays are in
`runs/contact-policy-evaluation/`; methodology, results and reproduction are
in [contact policy evaluation](docs/contact_policy_evaluation.md). Both
conditions use revision 10, the 200 HP ship catalog and the same indexed
random streams, scenario and opponent. Six pairs cover seeds 42–44 and both
seats. Baseline metrics reproduce the archived run, including two byte-exact
action traces. The seed-42 team-0 pursuit replay was checked in Chrome.

Drone 7 first saw an enemy at tick 25, first hit at result tick 28, hit seven
times and died at tick 40; its baseline counterpart moved 114 times and never
shot. Both games were wins, with score +0.270833 versus +0.083333. Archived
observation probes reproduce the drone pursuit and tank 3 cooldown cases;
the tank died at tick 28 in the new trajectory. Across all six pairs,
hit-bearing contact episodes changed from 127/703 to 89/211, shots from
158 to 222, damage dealt from 3,928 to 4,797 and damage received from 3,355
to 4,590. Mean score fell from +0.024306 to +0.003472; three pairs improved
and three worsened. These small, single-map results do not establish an
overall performance gain.

The pursuit replay lasts 144 ticks with 15 destructions. Unit 2 hits tank 11
at tick 45 and holds position on the next decision despite eight legal moves,
with the target still visible and in range. All four seed-42 replay action
traces reproduce their states and scores through the engine.

The separate 72-trial ship-health sensitivity check supports proposing 230 HP,
but it is not an approved catalog change. The active value remains 200 HP.
See the evaluation document for controlled outcomes and protocol limits.
The user-approved training pause continues: no training or optimization until
explicitly requested. Future revision 10 RL integration must version its
inputs, outputs and checkpoints and preserve the historical pilot; visible
ally positions remain a later ablation.

## Symmetric pursuit replay

The user requested pursuit on both teams on 13 December 2026. A separate
seed-42 match with the same revision 10 scenario and both teams using
`ContactPursuitPolicy` is available in `runs/contact-policy-both-42/`. The
new `--both-pursuit 42` option records observations for all 16 units.
The evaluation against the fixed reference remains available through the
original command. Team 0 wins 13 to 10 surviving points at tick 360.
Tank 8 moves into range at tick 175 and hits tank 0 at tick 176. Tank 10
and ship 5 do not encounter one another in this trajectory. Rechecking
tank 10's historical report separately shows that the new policy chooses
south at decision tick 117 and makes ship 5 a legal target at tick 118.
The complete replay reproduces through the engine and loads in Chrome.

## Tactical reference policy

The user approved implementing persistent exploration, contact pursuit,
reacquisition and exposure-aware movement. The scripted implementation
is documented in [the tactical policy report](docs/tactical_policy.md).
The prior pursuit policies and historical experiment entry points are
preserved. The revision 10 tactical evaluation uses 12 matches on Les
Trois Passes with three seeds, same-policy controls and both mixed seats.
Results and seed-42 standalone replays are in `runs/tactical-policy-verified/`.
With both teams tactical, the median first contact is tick 5 versus tick
37 for the pursuit controls. All 16 units in each tactical mirror match
score a hit. Mixed tactical teams win five of six matches with mean
normalized score +0.204861. Seed 43 still records 252 quiet ticks.
The historical tank 0 dodge was verified independently using the original
decision report and action batch. The training pause remains in effect.

## Revision 10 RL integration

The version 3 profile in `configs/individual_rev10.yaml` uses Les Trois
Passes across all splits, with revision 10 rules, 360 half-second ticks,
the approved 200 HP ship catalog and 4/2/2 units per side. The schema 2
heads encode a missing or present incoming fire sector and eight masked
pivots. Rollout, fitness, validation and test have disjoint seed streams.
Both seats run against the fixed references. Episode reports include
first contact, first attack, first hit and contact conversion.

The inference command in [the pilot instructions](docs/individual_rev10.md)
ran eight full validation games at seed 42 without optimizer steps.
The initial roster submitted 11,441 pivot actions and 19 attack actions
and scored -0.138021 on average. These are measurements of an untouched
initial roster. Synthetic PPO tests cover both heads for each unit type,
reproducible resume and schema compatibility. Revision 9 and its 120-tick
configuration remain available through their original entry points and
archived runs. The new pilot is ready to start. Training remains paused.

## Revision 10 pilot launch

The user authorized the pilot on 13 December 2026. Three runs are under
`runs/erl-rev10-pilot/seed-{42,43,44}/` using the version 3 inputs from
`configs/individual_rev10.yaml`. Each runs on CPU with one PyTorch worker
thread and one interoperation thread. It uses three generations and
160 games per seed, 480 games overall, with 172,800 simulation ticks as
an upper bound. The three initial checkpoints and input hashes were checked.
All 108 distinct trial seeds were verified across the four schedules and
three roots. Trials use both seats on the same approved fixed map.

The runs start from fresh weights. Resume a stopped seed only with its
original output folder, seed, device, thread settings and source. Report
generation-one to generation-three validation change by seed, final test
results by opponent and the pivot, attack and reward diagnostics. The
pilot is complete. An interruption occurred after generation two. All three
runs resumed from the verified generation-two checkpoints using the original
inputs, seed and thread settings.

The campaign completed 480 games, 171,504 ticks and 108 optimizer steps.
Validation mean fell from -0.152778 in generation one to -0.202257 in
generation three. Seed deltas were -0.028646, -0.127604 and +0.007813.
The 48-game final test mean was -0.185330 with one win, one draw and 46
losses. The champions lost all 24 test matches against pursuit. They
averaged -0.249132 against pursuit and -0.121528 against random movement
with attack priority. Generation-three validation contained 58.40 percent
pivot proposals, compared with 58.67 percent in generation one. Only
201 of 25,864 PPO rollout ticks changed the score. The pilot provides no
evidence of consistent improvement.

`runs/erl-rev10-pilot/summary.json` contains the verified contact and
score aggregates. All 12 generation checkpoints and all 18 final exported
heads were reloaded or matched to their fingerprints. No further campaign
was started.

## Revision 10 pilot behavior audit

The best fixed-validation champion was seed 42, generation 2, `ppo-2-1`
(mean −0.096354). Its first pursuit fixture was reproduced in both seats
using archived trial seed 12060120700833472423. The two standalone HTML
replays, traces and diagnostics are in
`runs/erl-rev10-pilot/behavior-audit`. The two terminal scores
(−0.166667 and −0.020833) and contact metrics matched the archive.

In the pair, 2,821 of 4,838 decisions were pivots. The model assigned
58.6 percent average probability to pivoting, close to the 58.3 percent
from equally weighting all legal outputs on those observations.
It fired twice on 27 decisions with a legal shot. Validation declined
mainly against pursuit while its pivot rate stayed near 58 percent. Two
of the three seeds replaced an older champion with a mutation that scored
better on the selection panel but worse on the unchanged validation suite.
See [the behavior audit](docs/rev10_pilot_behavior.md).

An inference-only sensitivity check used the same champion and eight
validation games with a cue-directed execution pivot mask. Mean score
improved from −0.096354 to −0.044271, attacks increased from 16 to 40 and
pivots decreased from 11,636 to 11. Four games improved, three tied and
one declined. This is exploratory validation on one chosen checkpoint.
It did not change production code or run an optimizer.

The audit proposed a policy-only, cue-directed pivot mask and a stable
common fitness panel for candidate promotion. The separately approved
imitation preparation uses authorized pursuit
actions, the existing team reward and fresh PPO experience. Its paired
comparison includes the teacher, imitation alone, imitation followed by
ERL/PPO, and ERL/PPO from random initialization. The replay audit used
inference only. Real training remains paused.

## Revision 10 imitation preparation

The approved preparation is implemented as an opt-in version 4 profile
in `configs/individual_rev10_imitation.yaml`. The two learned ERL arms
use the same goal-free execution regime, existing reward and budgets.
They keep per-instance observations and use type-shared weights. The
goal head stays unused and frozen in this profile. Record the teacher's
legal action against the actual execution mask, with no synthetic
destination label. A dedicated training seed stream, versioned dataset
manifest and separate post-imitation checkpoint isolate this phase from
on-policy collection. The old goal-conditioned settings remain
available. Use the archived source for strict historical checkpoint replay
or resumption.

The comparison command evaluates the rule teacher, a predeclared warm
member, and matched ERL champions with and without imitation. Both
fixed opponents and both seats share evaluation fixtures. The predeclared
warm member versus a selected ERL champion is descriptive, while the
two matched ERL arms isolate the effect of imitation under the new
profile. The [imitation protocol and commands](docs/individual_imitation.md)
document the budgets and phase boundaries. Tiny fixture and synthetic
PPO tests check legal labels, seed separation, checkpoint compatibility,
resumption and inference-only comparison. No full demonstration
collection or real training has started. The optional pivot restriction
tested in the separate audit is absent from this profile.

Verification passed 474 tests and seven subtests, Ruff, both distribution
builds and the headless example. Regenerating the two audit replays from
the archived pilot package reproduced both HTML file hashes exactly.

## Revision 11 drone pivot rule and pilot selection

The user approved removing drone pivots from the game. Revision 11 preserves
the revision 10 map, catalog, durations, damage, scoring and observation
rules. The game session masks all eight drone pivot directions and the
engine rejects direct drone pivot submissions before the tick begins.
Drone headings still follow movement. Tanks and ships retain their pivot
actions. The replay schema is unchanged, and new revision 11 recordings
carry the rules revision. Revision 10 keeps its historical pivot behavior.

Use `configs/individual_rev11_imitation.yaml` for the next pilot. It selects
`contact_mix_v2` with the same four paired fitness fixtures per generation
and an equal allocation to the two references. Challengers and incumbent
share the panel, and a tie retains the incumbent under the default elitism
settings. Rollouts retain current/historical opponents alongside the fixed
references. Fitness, demonstrations, validation and test remain separated.

The policy-only cue restriction was also checked on the generation-two
champions for seeds 43 and 44 under archived revision 10. Across 24 paired
matches in total, the mean improved from −0.180 to −0.089, with 15 improved,
five tied and four worse. This comparison combines the drone and cue
restrictions, so it leaves the incremental benefit for tanks and ships
under revision 11 open. The next pilot has only the drone restriction.
Real training remains paused.

Verification passed 478 tests and seven subtests, Ruff, both distribution
builds and the headless example. The revision 11 profile completed all
eight validation games in inference mode with zero optimizer steps. The
current replay parser also loaded the historical 361-frame recording
containing 180 drone pivots.

## Revision 11 imitation-only gate

The user approved evaluating imitation before deciding whether to invest
in evolution. Roots 42, 43 and 44 each used six paired teacher
demonstrations on Les Trois Passes, three passes of action imitation and
a predeclared warm roster at slot zero. They played eight games per root
against the teacher on a separate validation namespace. In total this
used 36 demonstration games (82,384 labels and 12,960 ticks), 3,912
supervised optimizer steps across twelve rosters and 24 held-out games
(8,640 ticks). No evolution generations, PPO updates or final-test games
ran.

The student scored −0.059 overall with six wins, two draws and sixteen
losses. It reached first contact at median tick 39 versus the teacher's
40, attacked on the first legal tick in 17/24 games, and took 213 of
446 legal shots versus the teacher's 519/519. Its resolved moves closed
distance to a visible out-of-range enemy on 432/955 occasions versus
725/735 for the teacher. There were 248 student pivots, none with a cue.
The demonstration archive contained 520 legal-shot labels and 22 tank
pivot labels. Both replays of the predeclared first pair are in
`runs/individual-rev11-imitation-audit/seed-42`; the student drew in
seat zero and won +0.0625 in seat one. The
[audit and budget proposal](docs/rev11_imitation_audit.md) document the
validation evidence, exact checkpoints and commands. An independent
repeat of that pair reproduced both HTML files byte-for-byte.

A targeted supervised comparison for legal-shot and pursuit situations
is proposed before a large evolution investment. After that gate, the
preferred first large branch is evolution-only with a fixed selection
panel and independent held-out schedules. The proposal is thirty
generation reports for each of three independent roots, about 3,672
games and 13.8 hours of equivalent serial simulation based on the
revision 10 timings. The shorter twenty-generation option is 2,472
games and 9.3 serial hours. Budget changes require an explicit,
fingerprint-preserving transfer of the warm population under the
current checkpoint validation. Full evolution and PPO remain pending
approval. The sealed final test remains untouched.

## Rule-initialized learning

On 26 December 2026 the user asked for learned units that start with the
rule-based behavior, are then free to change it through training (gradient
descent or another method), and compete against the rule-based units. This
replaces the targeted supervised comparison as the next direction.

The opt-in version 5 profile `configs/individual_rev11_residual.yaml` adds a
learned correction, initially zero, to the action probabilities of
`ContactPursuitPolicy`. The untrained policy scored level with `pursuit` in 24
games at each of four exploration rates. See
[the profile, checks and limits](docs/individual_rule_residual.md).

Awaiting user validation beyond the pilot: the 5 percent exploration rate, 20 PPO epochs, the
number of generations and roots, and pursuit rather than the tactical policy as
the starting behavior. The user then approved a pilot with these values on three
roots (42, 43, 44) and ten generations each. Its fixed protocol is in the
profile document. Longer campaigns still need approval.

The pilot is complete. Champions gained +0.015 on average over their untrained
rosters against `pursuit` (standard error 0.008, three of three roots positive),
which meets the exploratory criterion. They are level with the rule (+0.002) and
never override its clear choices. The user then approved a
second pilot in which PPO updates accumulate instead of being discarded when they
lose a noisy eight-game selection: three roots, thirty generations, protocol in
the profile document. It is complete. Two final rosters stayed level with the
rule. Root 43 beats it: +0.030 (SE 0.006) over 192 confirmation games chosen
after the result was noticed, 99 wins, 33 draws and 60 losses. Its gain comes
entirely from the southern start (seat 0: +0.065, seat 1: -0.011 over 288 games),
so report both seats from now on. On 28
December 2026 the user approved a third pilot with four times more rollout games
per update (`contact_mix_v3`), to test whether success becomes consistent across
roots. Its fixed protocol is in the profile document.

## Cloud handoff

Start a new ChatGPT or Codex session with
[the cloud handoff](CLOUD_HANDOFF.md). It identifies the current experiment,
the approved rules, prior decisions and the artifacts needed to continue.
The handoff archives contain revision 11 demonstrations, warm checkpoints
and replays, alongside the previous research results. The guide also
provides a reproduction path from the source checkout. Use the archived
source and configuration snapshots for strict checkpoint recovery.

## Reinforcement learning on the tactical policy (current direction)

On 28 December 2026 the user asked for an AI that starts as the tactical policy and
becomes clearly smarter than it through reinforcement learning. The tactical policy
replaces contact pursuit as base and opponent. The third rule-residual pilot was
stopped after two generations.

- **User decision:** keep the original `TacticalPolicy` unchanged as the simple,
  understandable base. Learn on top of it with PPO. Do not hand-tune its rules or
  replace reinforcement learning with a search over its parameters.
- An evolutionary search over tactical parameters was started without asking, then
  stopped and removed at the user's request. It is in commit 1b6f881.
- A PPO correction of every single tactical action showed no measurable learning signal
  in 48 games per exploration rate, so it was never trained.
- The replay viewer has a speed selector from 0.25x to 4x. At the user's request it also
  shows fields of view: per team, per clicked unit, and combined for one team.
- PPO now learns when to use six short maneuvers around the unchanged tactical policy
  (profile version 6). This has a measurable signal. Design and the fixed pilot protocol
  are in [docs/individual_tactical_ppo.md](docs/individual_tactical_ppo.md). Roots 42 to 45
  write to `runs/tactical-ppo/`. Do not edit `src/gmcs` during a run.
- The pilot is complete and does not reach its goal. All four roots recover their
  exploration cost (about -0.12) and end level with the tactical policy: -0.021, +0.040,
  -0.007 and -0.017. Root 43 met the criterion on set 8 but not on 384 new games
  (+0.014, SE 0.008). Fixture sets 8 to 12 are used.
- The user will watch a game to judge the behavior. On 28 December
  2026 they approved the same training for about ten hours, 160 generations instead of 24. Its fixed
  protocol is in the profile document. Runs write to `runs/tactical-ppo-long/` from a frozen
  copy of the source, so `src/gmcs` can change in the main checkout meanwhile.
- The long run is complete and all four roots succeed on set 13: +0.144, +0.163, +0.293 and
  +0.321 against the tactical policy, 665 wins, 12 draws and 91 losses in 768 games. Against
  pursuit they are worse than the pure tactical policy (+0.311 on set 14, against +0.135 to
  +0.196), so they specialized. Root 44 beats the other three. Fixture sets 13 and 14 are used.
- The user asked on 29 December to vary the opponents. They approved a first run,
  then paused it to improve the scripted base first. The squad runs below replace it, and its
  profile version 7 was removed. The frozen opponents are in
  `runs/tactical-ppo-long/ia-entrainees/`, sent to the user as `ia-entrainees.zip`.
- The squad policy is the tactical policy plus two rules: drones step back while
  reloading, tanks drive straight at an enemy out of range. It scores +0.174 against the
  tactical policy, matches it against pursuit and beats networks 43 and 44, but loses to 45. See
  docs/squad_policy.md. The tactical policy is unchanged and must stay so.
- The user approved PPO training from the squad policy on 29 December. Profile version 8, roots
  50 to 53, `runs/squad-ppo/`. The protocol is in docs/individual_tactical_ppo.md.
  Done: all four beat the squad policy (+0.10 to +0.24). Only root 50 met every criterion, and
  sets 16 and 17 did not confirm it: it only ties with network 45. Results are in the same document.
- The user approved a run ten times longer with networks 44 and 45 as extra opponents: roots 54 to
  57, `runs/squad-ppo-long/`. Done: all four beat the squad policy by more than before (+0.29 to
  +0.33), but all are weaker than it against pursuit (-0.03 to -0.05) and none beats every other
  network. Root 57 is the best and does not beat network 51. No root met the criterion.
- The user approved a run with more pursuit games and networks 50 to 57 as extra opponents: roots
  58 to 61, `runs/squad-ppo-mix/`. Done: root 60 meets every criterion on set 19 and again on sets
  20 and 21. It beats its base (+0.19), all ten networks, and stays level with it against pursuit
  within 0.02. Roots 58, 59 and 61 each fail one criterion or more. All opponents were training
  opponents, so generalization is not shown. Root 60 is the reference AI.
- On 30 December the user restated the goal of the project: compare autonomous units with a system
  led by a general, to build and train it, and to check whether it is stronger than independent
  units. They then rejected a general that gives orders to frozen root 60 units.
  **Approved:** the general is a hive mind. One AI receives everything its units know and controls
  every unit at every instant. Units need no ability of their own. It needs no gameplay rule change.
  **Design chosen by the implementer, not yet reviewed by the user:** described
  in [the centralized control document](docs/centralized_control.md). The control is the same network commanding each
  unit alone. A full campaign still needs the user's approval.
- On 30 December the user approved removing what was left of the imitation experiment: its module,
  three scripts, two profiles (version 4), the warm start option and its tests. Commit `5bdcb9d` is
  the last one with them. The result documents stay. `scripts/restore_experiment_source.py` stays
  too, because it restores any archived run.
  In six recorded matches, a unit saw no enemy in 46% of the moments when
  its team saw one (tanks 67%, ships 49%, drones 17%), so shared reports can matter.
- The user asked for a realistic 3D match viewer for non-technical judges, with real vehicle
  models, real-time action and few slow motions. The prototype is in `prototypes/viewer3d/`. Its
  assets and pages are outside source control and were sent to the user. The 2D viewer stays.
- The user approved an automatic camera that anticipates losses, picks the main fight, keeps the
  sides oriented and varies the pace, with drone views from time to time. It is in
  `src/director.js`. On the two published matches it frames 22 of 23 losses, against 18 before.
  An optional mode that explains the trained AI's choices was proposed, not approved.
- The user asked to publish this viewer on Vercel, open in one click, configured like their Aello
  project, through GitHub and without an access token. The public static site is built by
  `website.py` into `prototypes/viewer3d/site/`, which the user agreed to keep in the repository.
  `vercel.json` at the root serves it. Vercel publishes `main` at https://gmcs-plum.vercel.app.
  The user approved pushing updates of this site to `main`.
  Other changes to `main` still need their approval.
- The user asked for the fastest possible training without losing quality. `simulator: native`
  plays identical matches in C, about 300 times faster per update than the 160-generation run.
- On 29 December the user approved removing eight scripts of finished experiments and their
  tests: the ERL pilot launcher, report, audit, fixed-map diagnostic and critic initialization,
  the revision 10 matchups, and the army-sizing and device benchmarks. Results stay in `docs/`.
  The scripts cited in the older sections above remain in commit 876b118.
- **Hive pilot done** (seeds 901 and 902 per system, 240 generations). All four runs beat the squad
  rules on average, by 0.04 to 0.11, but 240 generations are too short and two seeds cannot compare
  the systems. Results are in [the centralized control document](docs/centralized_control.md).
- On 30 December the user asked to keep only the C simulator and leave in Python what is better there.
  Done: the Python engine, its scripts, profile versions 1 to 5, the paired pilot runner, the notebook
  and the engine benchmark are removed. The 3D recorder, the example and the tests use the simulator.
  Before removal, both engines played 715 more games and 84,294 ticks of random crowds identically.
  Afterwards, the new package reproduced 488 archived evaluation games and the first generations of
  three archived runs (hive 901, independent 902, root 60), to the same network fingerprints.
  `bd62768` is the last commit with the Python engine.
- On 30 December the user asked for the plan of the full hive against independent campaign.
  **Approved and launched the same day:** eight networks per system, 2,400 generations, seeds 1001 to
  1008, about four to six hours. Runs write to `runs/hive-campaign/` from a frozen copy of the source.
  After a stop, run `runs/hive-campaign/launch.sh` again: it resumes. Progress is in `logs/status`.
  When all sixteen are done, run `scripts/compare_hive.py` once with fixture set 1. The decision rule is in [the centralized control document](docs/centralized_control.md)
  and in `scripts/compare_hive.py`. The user launched it after being told that the hive's menu of
  orders includes "follow the squad rules" as its starting behavior.
- On 30 December the user chose the name **centralized control** (« contrôle centralisé ») instead of
  hive mind, and removed the third option, the hierarchical mode. The project compares two systems
  only: centralized control and independent units. The mode is gone from plans and example profiles.
  The texts are renamed. **To do after the campaign:** rename `hive` in the code, profiles and
  scripts, keeping saved networks loadable.
- On 30 December the user asked to prepare the step to 16 units a team while the 8-unit campaign runs.
  Done: the enlarged map, the unit setup and the two `campaign16` profiles. Networks trained for 8
  units can now play in larger teams. At 8 units, seven archived networks score exactly as before.
  At 16 units these networks lose to the squad rules they used to beat, because they only know their
  setting. **Proposed, awaiting approval:** a pilot, then a campaign of about 15 hours, with a rule
  that decides whether the gap grows. See
  [the centralized control document](docs/centralized_control.md#next-step-16-units-a-team).
- On 30 December the user asked whether density, composition and duration make tactical sense, and for a
  first design of 32 and 64 units. **Decided by the user:** sizes are powers of two, up to 64, not 80.
  **Proposed, awaiting approval:** [From 8 to 64 units a team](docs/scaling.md). Same density and same 4-2-2
  groups, but several starting groups, maps with real passes and inlets, and limits of 360, 720, 1,080
  and 1,440 ticks. The two `campaign16` profiles still hold the first version: do not launch them.
- On 30 December the user approved the starting groups and the rest of the scaling proposal, except the maps: they
  want more mountain chains, which commit units to an area for longer, and like the archipelago look.
  They asked to lengthen the 8-unit games and restart that training, to do the missing work for 32
  and 64 units, then to speed up training, because a week is too long.
- **8-unit campaign restarted from zero** with 720 ticks: `configs/campaign8_centralized.yaml` and
  `campaign8_independent.yaml`, same seeds 1001 to 1008, in `runs/campaign8/`. After a stop, run
  `runs/campaign8/launch.sh` again: it resumes. When all sixteen runs are done, run
  `scripts/compare_systems.py` once with fixture set 1. The stopped runs stay in `runs/hive-campaign/`.
- `hive` is renamed `centralized` in the code, profiles and scripts. Networks saved as `hive` still load.
- On 30 December the work for 32 and 64 units was finished, as asked. The simulator accepts 64 units a team and
  maps of 128 × 128. A profile gives the starting groups. The maps have mountain chains and inlets. A new network reads
  lists of units of any length (`policy_schema: 3`), and its learning step runs in C. Limits are 720, 1,020, 1,440 and
  2,040 ticks. Measures, times and open points are in [From 8 to 64 units a team](docs/scaling.md).
- **Speed:** a campaign of 16 networks should take about 3 hours at 8 units, 11 at 16, 28 at 32 and three days at 64.
- **8-unit campaign restarted with the network with lists, approved by the user on 30 December.** Same seeds 1001 to
  1008 and same rule. Runs are in `runs/campaign8-lists/`. After a stop, run `runs/campaign8-lists/launch.sh` again: it
  resumes. When all sixteen runs are done, run `scripts/compare_systems.py` once with fixture set 1. This replaces the
  runs of `runs/campaign8/`, which are kept, stopped and not evaluated.
- **Proposed, awaiting approval:** pilots at 16, 32 and 64 units.
- On 30 December the user asked to move in the 3D viewer with ZQSD or its QWERTY equivalent, and found the yellow
  health bars strange. Done and published: the keys work by place on both keyboards, and bars keep the team's color.
- The user then asked for a camera like Total War, turning with A and E (Q and E on QWERTY), and found the mountains
  strange. Done and published: height moved to R and F, and mountains now have slopes, crests and eroded gullies.
- The user then found that the viewer looked like an old console game and asked for HD textures. Done and published: 2K
  aerial photographs, fine grain near the camera, conifers, cut stones and dense grass. The site weighs 14 MB instead of 9.
- **8-unit campaign finished on 30 December: undecided by the rule fixed in advance.** Duels +0.043 for centralized control,
  interval -0.006 to +0.092. Outside opponents +0.065, interval +0.045 to +0.084. Both systems had nearly stopped improving. Tables are in
  [the study](docs/centralized_control.md#result), raw files in `runs/compare8-lists/`. The comparison must not be run again.
- **Proposed, awaiting approval:** the 16-unit pilot, the next step to see whether the gap grows with the size of the teams.
- The user wants times given in French local time.
- **16-unit pilot approved by the user on 30 December.** Seeds 911 and 912 per system, 240 generations, `gamma: 0.98`. Runs are in
  `runs/pilot16/`, with `launch.sh` to start or resume. The plan is in [the study](docs/centralized_control.md#next-step-16-units-a-team).
  The 16-unit campaign still needs the user's approval.
- **16-unit pilot finished on 30 December: check failed.** Only centralized 911 beats the squad rules (+0.013). The three others are 0.04 to
  0.06 below, while all eight 8-unit networks measured had passed at the same point. Do not launch the 16-unit campaign as it is.
- **Proposed, awaiting approval:** a second pilot of about two hours: the same four runs continued to 720 generations, and four with `gamma: 0.986`.
- **Second 16-unit pilot approved by the user on 31 December**, with one change they asked for: to begin with, train only against the
  scripted policies that are the best on this map, squad and tactical (`opponent_schedule: best_rules_v1`). Eight runs of 720
  generations, `gamma` 0.98 or 0.986, in `runs/pilot16-rules/` with `launch.sh` to start or resume. The plan is in
  [the study](docs/centralized_control.md#second-pilot-at-16-units). The 16-unit campaign still needs the user's approval.
- **Second 16-unit pilot finished on 31 December: six networks of eight beat the squad rules at 720 generations**, against two at 240. All four independent
  networks pass, but centralized control passes only with `gamma: 0.986`. By the rule fixed in advance, 0.98 stays (0.986 is better in two pairs of
  four). All eight got worse against opponents they never met. Tables are in [the study](docs/centralized_control.md#result-of-the-second-pilot-at-16-units),
  raw games in `runs/pilot16-rules/evaluation-games.json`. Do not launch the 16-unit campaign as planned.
- **Third 16-unit pilot approved by the user on 31 December.** The eight networks continue from 720 to 1,440 generations, half of the games against
  squad and tactical, half against four frozen networks of the second pilot, two per system. Runs are in `runs/pilot16-mixed/`, with `launch.sh` to start
  or resume. The plan is in [the study](docs/centralized_control.md#third-pilot-at-16-units). The 16-unit campaign still needs the user's approval.
- The `--start` option of the command line was read but not passed on. It is fixed and tested. No earlier run used it.
- **Third 16-unit pilot finished on 31 December: seven networks of eight beat the squad rules at 1,440 generations.** Centralized 911 with `gamma: 0.98`
  never learned. By the rule fixed in advance, `gamma: 0.986` is kept, because its four networks learn, and play stops narrowing. Tables are in
  [the study](docs/centralized_control.md#result-of-the-third-pilot-at-16-units), raw games in `runs/pilot16-mixed/evaluation-games.json`.
- **Proposed, awaiting approval:** the 16-unit campaign with the [revised plan](docs/centralized_control.md#campaign-plan): eight networks per system, 2,400
  generations, `gamma: 0.986`, opponents of the pilots, about 15 hours. Its profiles and launcher are not written. `configs/campaign16_*.yaml`
  still hold the first plan. Keeping every generation would take about 30 GB, more than the free disk: keep only some.
- On 31 December the user asked to see a 16-unit game on the site. Published: centralized 912 (`gamma: 0.986`, 1,440 generations) against the squad rules, which
  opens first, and against independent 911 of the same pilot. They were picked because they are lively and are not evidence. Both can be recorded again with `runs/viewer3d/match16.yaml`.
- **16-unit campaign approved by the user on 31 December**, who asked for regular checks that it is not down. Runs are in `runs/campaign16/`, with `launch.sh` to start or
  resume. Each network runs in two parts, `start` (720 generations) then the rest (1,680). When all sixteen are done, run
  `scripts/compare_systems.py` once with fixture set 1, following [the plan](docs/centralized_control.md#campaign-plan). An hourly check watches it: delete it at the end.
- **16-unit campaign finished on 1 January 2027: undecided by the rule fixed in advance, leaning toward centralized control.** Duels +0.069, interval −0.003 to +0.141, 67% won.
  Outside opponents +0.062, interval +0.024 to +0.100. Growth of the gap since 8 units: undecided. Tables are in [the study](docs/centralized_control.md#result-of-the-campaign-at-16-units),
  raw files in `runs/compare16/`. The comparison must not be run again. The hourly check is deleted.
- On 1 January the user asked whether games should be longer. **No:** unfinished duels stop fighting early, and four times more time changes almost nothing. Survivors see each other but stay
  out of range. See [the diagnosis](docs/centralized_control.md#why-duels-reach-the-limit).
- **Decided by the user on 1 January: no objective to hold.** The game rules and durations stay as they are. Do not propose it again.
- **Confirmation at 16 units approved by the user on 1 January 2027.** Sixteen new networks per system, seeds 1301 to 1316, same training, same rule, fixture set 2. Runs are in `runs/confirm16/`, with
  `launch.sh` to start or resume and `check.sh` for the state. The plan is in [the study](docs/centralized_control.md#confirmation-at-16-units). Do not read results before the 32 runs are done. About 28 hours.
  Three more cloud sessions approved by the user trained seeds 1307 to 1316 and sent their networks, encrypted, on the temporary branch `claude/confirm16-share` (`share/done/`). The key is in `share.key`
  of the first session's scratchpad and in the first message of the other sessions, never in the repository.
- **Confirmation finished on 2 January 2027: centralized control is stronger at 16 units, by the rule fixed in advance.** Duels +0.109, interval +0.075 to +0.143, 75.6% won. Outside opponents +0.072, interval
  +0.048 to +0.095. No reservation about training length. The gap seems larger than at 8 units (+0.043), but this measure was not planned. Tables are in
  [the study](docs/centralized_control.md#result-of-the-confirmation-at-16-units), raw files in `runs/compare-confirm16/`. The comparison must not be run again. The hourly check is deleted.
  The temporary branch is kept for now: it is the only copy of twenty networks outside the first session's container. Delete it when the user agrees.
- **Pilot at 32 units approved by the user on 2 January 2027.** Two networks per system, seeds 931 and 932, 720 generations from the rules, `configs/pilot32_*.yaml`. Runs are in `runs/pilot32/`, with `launch.sh` to
  start or resume and `check.sh` for the state. The plan is in [the study](docs/centralized_control.md#pilot-at-32-units). Two to three hours on one machine. More machines would not make it faster.
- **Standing request of the user, 2 January 2027:** when a pilot or a long training ends, put its best game on the [viewer site](prototypes/viewer3d/README.md). Say on the site what the networks are, and choose a lively game that ends before the limit.
  The games are shown because they are lively, not as evidence. The user also wants a good game of 32 against 32 there, from the pilot at 32 units.
  The game of the confirmation at 16 units is published and opens first: centralized 1311 against independent 1311, `runs/viewer3d/confirm16.yaml`. It replaces the pilot's game between the same two systems.
- **Not approved:** a campaign at 32 units and anything at 64. Several machines would make a campaign faster.
