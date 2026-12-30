# Action imitation before individual ERL

> The imitation code, profiles and scripts were removed on 30 December 2026. Commit `5bdcb9d`
> is the last one that contains them. The results below stay valid.

**Status:** the revision 11 imitation-only comparison is complete, see [its audit](rev11_imitation_audit.md).
The training pilot described here was not launched. The current direction is
[PPO from a scripted policy](individual_tactical_ppo.md).

This is preparation for a new experiment, not evidence that imitation or PPO
improves play. No demonstration campaign or training campaign is started by
loading the configuration. Launching the pilot still requires authorization.

## Approved comparison

The revision 11 profile, `configs/individual_rev11_imitation.yaml`, is
the configuration for the next pilot. It uses the setup below with
drone pivots disabled in the game and a separate fixed selection panel.
The revision 10 profile remains available for reproducing historical
conditions. Each dataset and checkpoint belongs to its own profile.

The separate version 4 profile `configs/individual_rev10_imitation.yaml` keeps
revision 10, Les Trois Passes, 360 half-second ticks, the approved 200 HP ship,
4/2/2 composition, team score reward and the existing observation information.
It compares A, the fixed `ContactPursuitPolicy`; B, a network immediately after
action imitation; C, imitation followed by ERL/PPO; and D, the same ERL/PPO
budget from random weights. It does not use the newer tactical reference as
the teacher. A is a scripted controller, never trainable network weights.

Both C and D use the same version 4 profile, initialization root seed, per-type
architecture, generation count, PPO settings, evolutionary settings, fixture
schedules and evaluation schedule. Their current/history opponents can diverge
as their policies evolve; their seed schedule and fixed opponents stay paired.
The old version 3 goal-conditioned pilot is not the random-initialization
control for this experiment. Repeat the entire protocol for multiple root seeds
and retain unfavorable or neutral outcomes. Treat the independent root seed as
the replicate when reporting uncertainty.

With the revision 11 profile's `contact_mix_v2`, the four paired fitness
fixtures stay fixed across generations, two pairs per reference. Each
candidate faces the same fitness fixtures as the incumbent. A tie keeps
the incumbent when it is in the candidate pool. The default profile
retains that candidate through elitism. Mixed current and historical
opponents continue to appear in rollout collection. Fitness, validation
and test use separate seed streams.

## Execution and information boundary

The teacher receives only the deciding unit's `UnitDecisionInput`. Its action
is encoded against that same input's raw legal mask. The eight pivot slots
are all disabled for a revision 11 drone. Each unit owns its teacher instance
and RNG. There is no shared report,
hidden target, privileged location, teacher goal label or evaluation trajectory.
Features are the existing schema 2 unit observation and three zero goal
features. The execution regime is explicitly `goal_free`; those zeros do not
apply HOLD's movement restriction. A legal teacher move remains legal during
imitation, network inference and PPO collection. No forced attack or contextual
pivot restriction is introduced.

The goal head is frozen, unused and unchanged throughout both C and D,
including evolution. This profile rejects external goal conditioning. The
historical goal-conditioned profile and its external goal interface remain
available through their original configurations. The new execution regime is
recorded in experiment/checkpoint metadata and portable head exports; loading a
head from another regime fails even when tensor shapes match.

Supervised learning uses masked action cross entropy on the execution head.
There is no goal loss, critic target, reward or PPO log probability in the
dataset. The encoder is shared with the execution critic: fitting the actor
can therefore change critic predictions even though the critic receives no
direct supervised loss. PPO subsequently collects fresh network experience;
demonstrations never enter the PPO trajectory buffer. No critic ablation is
included in this protocol.

## Dataset and budgets

`prepare` requires an explicit even number of trial pairs. Each pair is played
in both seats against one fixed opponent; the two opponents are balanced.
Demonstrations use reserved unsigned 64-bit seed stream 7, distinct from
rollout, fitness, validation and test. Decimal seed strings in the dataset and
comparison schedules avoid precision loss in JSON readers. Only training
matches can enter the dataset. The versioned records contain the deciding
unit's encoded features, legal mask, actual action index and fixture/decision
provenance. No goals are inferred from actions.

The dataset manifest records teacher identifier `contact-pursuit-v1`, source
digest/archive, input YAML hashes, catalog, root seed, complete trial schedule,
game/tick budget, sample count and observed outcomes. Reading validates the
checksum, exact source/configuration, legal action labels, feature dimensions,
zero goal conditioning, both seats, initial unit ownership and training seed
schedule. There is no random train/evaluation split of individual rows.

`fit` requires explicit epochs and learning rate and records minibatch size,
optimizer steps, sample count, elapsed supervised time and each roster's
fingerprint. Every independently initialized roster retains its original
version and receives the same dataset. The separate `post-imitation.pt`
checkpoint contains no PPO experience and starts at generation zero. The
demonstration games and supervised optimizer budget are reported separately
from the identical C/D PPO budget. The immutable dataset, source archive and
warm checkpoint must be kept with the results outside source control.

## Commands after launch authorization

Run these in PowerShell from the project directory with the learning and dev
extras installed. The numbers below are an explicit example launch budget,
not an executed campaign or an approved performance claim. The commands
prepare 12 pairs (24 training games), then run three passes of action imitation
with minibatches of 256 for each population member. All output directories
must be new. Use independent directories and `--seed 43` / `--seed 44` for
the other replicates; never reuse demonstrations from another root.

```powershell
.\.venv\Scripts\python.exe -m gmcs.individual.imitation prepare configs/individual_rev11_imitation.yaml --seed 42 --pairs 12 --output runs/imitation-42/demos
.\.venv\Scripts\python.exe -m gmcs.individual.imitation fit configs/individual_rev11_imitation.yaml --seed 42 --dataset runs/imitation-42/demos/demonstrations.json --epochs 3 --learning-rate 0.003 --batch-size 256 --output runs/imitation-42/warm
.\.venv\Scripts\python.exe -m gmcs.individual configs/individual_rev11_imitation.yaml --seed 42 --warm-start runs/imitation-42/warm/post-imitation.pt --output runs/imitation-42/c
.\.venv\Scripts\python.exe -m gmcs.individual configs/individual_rev11_imitation.yaml --seed 42 --output runs/imitation-42/d
.\.venv\Scripts\python.exe -m gmcs.individual.imitation compare configs/individual_rev11_imitation.yaml --seed 42 --warm-start runs/imitation-42/warm/post-imitation.pt --imitation-ppo runs/imitation-42/c --random-ppo runs/imitation-42/d --split validation --output runs/imitation-42/validation
```

The ERL loop records each arm's own test at the final generation. Freeze
the design and validation interpretation before reading those results or
running the four-arm test comparison:

```powershell
.\.venv\Scripts\python.exe -m gmcs.individual.imitation compare configs/individual_rev11_imitation.yaml --seed 42 --warm-start runs/imitation-42/warm/post-imitation.pt --imitation-ppo runs/imitation-42/c --random-ppo runs/imitation-42/d --split test --output runs/imitation-42/test
```

C may first stop with `--until 1`; to resume, keep every setting and source
byte identical, including the device. Its run folder archives the warm-start
checkpoint, so the complete resumption command is:

```powershell
.\.venv\Scripts\python.exe -m gmcs.individual configs/individual_rev11_imitation.yaml --seed 42 --resume --warm-start runs/imitation-42/c/post-imitation.pt --output runs/imitation-42/c
```

D resumes with its original command plus `--resume`. A warm checkpoint trained
on CPU must start ERL with the same CPU settings; implicit device changes fail
the strict protocol check. Source/configuration mismatches fail rather than
silently reinterpreting historical checkpoints. Resume historical pilots with
their archived source and inputs, not this modified package.

## Evaluation and interpretation

`compare` requires complete C/D runs, verifies that C starts from B and D has
no warm start, and plays all four candidates against `random_attack` and
`pursuit` on exactly the same held-out seeds in both seats. Validation and test
are separate streams; comparison creates no PPO samples or optimizer steps.
Primary outcome is normalized terminal team score and its paired C-minus-D
difference. Each match also reports first visible enemy, first available legal
attack, first attack action, first hit, contact episodes, episodes with an
attack/hit and their conversion rates. Contact/availability ticks are decision
ticks; attack/hit ticks are resulting event ticks, one later.

B is predeclared as population slot zero after imitation; C and D are final
champions selected by training fitness, not held-out performance. The report
includes these selection rules, policy versions and fingerprints. Consequently
B versus C is descriptive and includes selection effects; C versus D is the
primary matched-budget PPO comparison. Fixed A and B comparisons describe
immediate imitation fidelity; they do not prove that PPO improves it. Never
select a warm member or adjust the protocol on test outcomes.

Targeted tests exercise two-tick train-only teacher fixtures, masked move
labels, zero goal features, frozen goals, seed separation, corrupt archives,
illegal labels, a separately saved warm checkpoint, synthetic PPO updates,
deterministic resumed ERL and inference-only A/B/C/D evaluation. They establish
integration and reproducibility, not learning quality.
