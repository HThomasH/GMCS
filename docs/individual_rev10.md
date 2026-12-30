# Revision 10 individual-policy pilot

> **History.** This experiment ran on the former Python engine. Its code, profiles and commands
> are in [commit `bd62768`](https://github.com/HThomasH/GMCS/tree/bd62768).

The [version 3 experiment](https://github.com/HThomasH/GMCS/blob/bd62768/configs/individual_rev10.yaml) uses Les Trois
Passes for training, fitness, validation and test. Both teams deploy four
tanks, two ships and two drones. The limit is 360 half-second ticks. The
[revision 10 catalog](../configs/units_rev10.yaml) gives ships 200 HP. The
pilot isolates performance on the fixed map. Generalization to other maps
requires a separate evaluation.

## Policy and time step

Observation and action schema 2 uses the same local information as schema
1 and adds nine indicators to both heads. They encode absence of a fire cue
followed by N, NE, E, SE, S, SW, W and NW. Exactly one is set. The sector
comes from the unit's own report and creates no sighting or target. The
execution head retains idle, eight moves and the existing target slots, then
appends eight pivot slots in compass order. The session's action mask decides
which choices are available. An external HOLD suppresses movement and still
allows a legal pivot.

With eight opponent slots there are 155 goal features and 158 execution
features. Goal selection has 19 choices and execution has 25. Units of a type
share the head weights and have distinct policy instances and memory.
Team score change remains the reward. A pivot consumes the current tick and
the normal rules govern the earliest retaliation on the following tick.

## Trial protocol

Each generation uses one random-legal-movement opponent that prioritizes
legal attacks, one contact-pursuit opponent and one current and one historical
roster for each of rollout and fitness. The historical slot uses a current
roster until history exists. Fixed references are balanced in validation
and test. The seed streams for rollout, fitness, validation and test are
disjoint and every trial plays both seats. Validation and test collect no
PPO trajectories. Terminal candidate score and per-match first contact,
first attack, first hit and contact conversion are reported alongside the
reward diagnostics. A contact episode is consecutive decision ticks in
which one candidate unit currently sees one enemy. Reports count episodes
with at least one attack proposal and episodes with at least one resolved hit.
Visibility at the start of decision tick zero is possible. Hits and attacks
use result ticks, beginning at one.

## Commands

From the project directory with the learning extra installed, run the
inference check into a fresh output directory. It plays an initialized
roster on the validation schedule and records zero optimizer steps.

```powershell
python -m gmcs.individual configs/individual_rev10.yaml --evaluate-only --seed 42 --output runs/individual-rev10-inference-42
```

Once starting training is authorized, the pilot can run for one generation
and continue from that checkpoint. Use separate output paths for seeds 43
and 44. Keep the seed, device, software and inputs the same when resuming.

```powershell
python -m gmcs.individual configs/individual_rev10.yaml --seed 42 --until 1 --output runs/individual-rev10-seed-42
python -m gmcs.individual configs/individual_rev10.yaml --seed 42 --resume --output runs/individual-rev10-seed-42
```

The manifest identifies the game revision, policy schema, seed, source,
resolved settings and input fingerprints. Individual head exports use
format 2 and reject incompatible legacy formats. The version 2 experiment
retains the revision 9 rules, 120 ticks, legacy heads and procedural
validation and test. Use the source and settings archived with a historical
run to resume it. The new pilot configuration uses CPU as the default
device. Inference verification and synthetic PPO tests establish plumbing
and reproducibility for the new format. Training quality remains to be
measured.

The seed-42 inference check completed eight matches and 2,749 simulation
ticks with zero optimizer steps. The initialized roster's mean score was
−0.1380 and its action proposals included 11,441 pivots and 19 attacks.
This starting behavior should be measured again on trained checkpoints.
The full suite passed 470 tests and seven subtests, with Ruff and both
package builds passing.
