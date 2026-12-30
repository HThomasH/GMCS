# Stage 11 · Evolutionary reinforcement learning

## Scope and task boundary

This stage exercises a single learning loop on **Cue Duel**. It makes no
performance claim about a GMCS decision architecture. It trains neither a
GMCS unit nor a team controller. Game rules, scores and the paired pilot
protocol are unchanged.

`gmcs.training.Task` declares a versioned name, input width, action count
and a factory for fresh episodes. Each episode exposes a private
`Observation` per player, takes two simultaneous action indices, returns a
scalar reward for player zero and exposes terminal fitness separately.
The mask must enable at least one action at every decision. The task owns
termination and must produce finite, nonempty episodes for PPO.

A new task can call the same runner from Python.

```python
from pathlib import Path
from gmcs.erl.benchmark import CueDuel, references
from gmcs.erl.experiment import run

state = run(Path("configs/erl.yaml"), Path("runs/example"), CueDuel(), references())
print(state.population[0].version)
```

Replace the task and reference mapping together. Each named reference
is a function of an observation and a generator that returns an action. It must use
only its observation and the provided random stream. The neural policy
offers the same interface through `model.choose`. Tasks and references
must be deterministic given their inputs, safe for concurrent calls and
free of shared episode state. Version their identifiers when their behavior
changes. A future GMCS adapter will need an authorized input encoder, stable
index-to-action mapping, variable-contact handling and a declared reward
strategy. No such adapter is exercised here.

## Generation lifecycle

1. Initialize independent actor-critics for generation one. Later generations
   inherit the previous ranking. When evolution is enabled, preserve the
   top `elite_count` entries and replace the rest with independent copies
   of uniformly sampled elites. Each scalar parameter receives zero-mean
   Gaussian noise with probability `mutation_rate` and standard deviation
   `mutation_std`. Both actor and critic evolve.
2. Freeze the pre-update population and a bounded history of distinct
   previous champions as opponents. Add the fixed reference callables.
   Draw separate common schedules for gradient collection and selection.
   Each trial chooses an available family by relative weight, then a
   version uniformly within that family. Sampling allows an agent to
   face its own frozen version. History starts empty. A champion may also
   remain in the current population.
3. Sample `gradient_candidates` distinct slots. Prefer new offspring in
   generations with breeding. If the budget exceeds the number of offspring,
   the remaining updates refine elites too. To guarantee unchanged elite
   carryover, keep the budget at or below population size minus elite count.
   Collect complete fresh episodes separately for each chosen version.
   PPO works on a private copy and assigns a new version on completion.
4. Evaluate every resulting candidate, including unchanged elites, on the
   same training fitness trials. Rank by mean terminal fitness, breaking
   ties lexically by version. The next generation inherits this ordering.
   Opponents keep their original parameters throughout steps 3 and 4.
   The same training pool serves both optimizers. PPO improvements can
   become elite parents and mutated descendants can receive PPO.
5. Measure the top-ranked candidate on the fixed validation suite. Evaluate
   the final generation's champion once on the test suite. Neither suite
   contributes gradients, rankings, opponents or stopping decisions.
   Checkpoint the ranked population and recent champions.

The population is a collection of feed-forward, float32 actor-critics with
a shared tanh hidden layer, a categorical actor and a scalar value head.
Masked logits exclude illegal actions. Full-batch PPO uses the minimum of
the unclipped and clipped probability-ratio objectives. Advantages are
discounted Monte Carlo returns minus rollout values. Returns restart at
each episode boundary. The loss adds half the mean squared value error.
The global gradient norm limit is 0.5. There is no replay buffer, entropy
bonus, reward shaping, bootstrapping or persistent optimizer state.

Every PPO batch carries the training split, version, SHA-256 parameter
fingerprint, masks, sampled actions, old log probabilities, values and
rewards. The optimizer verifies provenance before updating. The same
batch supports the configured epochs against fixed old probabilities.
The trainer then discards it. Each refinement starts a fresh Adam optimizer,
which avoids assigning a parent's moments to a mutated child. The trade-off
is losing momentum across refinements.

## Budgets and ablations

The [version 1 YAML](../configs/erl.yaml) lists every setting. Omitted
settings use the `Settings` defaults except for the required version.
Unknown and duplicate keys fail at load time.

| Setting | Meaning |
| --- | --- |
| `seed`, `generations`, `population_size`, `hidden` | Unsigned 64-bit root, total generations, models per generation and hidden width |
| `evolution`, `elite_count`, `mutation_rate`, `mutation_std` | Breeding switch, retained count and mutation parameters |
| `gradient_candidates`, `rollout_episodes`, `epochs` | Refined slots per generation, fresh episodes per slot and optimizer steps per batch |
| `learning_rate`, `gamma`, `clip` | Adam rate, return discount and PPO ratio clip radius |
| `fitness_episodes` | Shared selection trials per candidate per generation |
| `validation_episodes`, `test_episodes` | Fixed reference trials per champion and final champion respectively |
| `current_weight`, `history_weight`, `fixed_weight` | Relative training opponent weights, renormalized over nonempty families |
| `history_size` | Maximum number of distinct past champions in memory |
| `workers`, `device` | Threaded episode workers and PyTorch device, either cpu or cuda |

Set `gradient_candidates` to zero for evolution alone. Set `evolution`
to false for independent PPO updates without breeding. Disable both to
test evaluation with fixed weights. A zero mutation rate preserves cloned
weights while retaining selection. Set a family weight to zero to exclude
it from training. Keep at least one of current and fixed positive for
generation one. Use zero history size with zero history weight to avoid
retaining champions. Fixed validation and test suites remain available in
all ablations.

For the supplied YAML, each generation uses 2 × 8 rollout episodes,
6 × 8 fitness episodes and 16 validation episodes. Eight generations
plus 64 final test episodes give **704 episodes**, **5,632 simultaneous
steps** and **64 Adam steps**. With a variable-length task the episode
budget remains fixed while the measured step budget can vary.

## Reproducibility and records

Protocol 1 derives seeds using NumPy `SeedSequence(root, spawn_key=(stream,
generation, index))`. The two output words form a low-word-first integer
whose top three bits are replaced by the stream ID. IDs 0 through 6 denote
initialization, breeding, gradient allocation, rollout, fitness, validation
and test. Generation zero covers initialization and fixed held-out trials.
Index zero seeds the schedule sampler. Episode indices begin at one.
Environment seeds are disjoint by phase. Each trial uses the seed directly
for its environment and child keys 1 and 2 for the two PCG64 policy streams.
Reference and model IDs are sorted before sampling. The held-out suites
cycle through sorted fixed opponents. Parallel collection returns results
in trial order. Selection uses no completion-order information.

The output directory contains the original YAML, a source ZIP, a manifest
with effective settings and runtime versions, an initial checkpoint and
one JSON metrics file and PyTorch checkpoint per completed generation.
Metrics include the paired trial plan, version IDs, parameter fingerprints,
outcomes per opponent, optimizer losses, returns, budgets and timing.
Elapsed time sums generation work, including evaluation, excluding imports,
initial model creation, checkpoint I/O and pauses between invocations.

Use `--until N` to stop at a complete generation and `--resume` with
the same output path and settings to continue. Repeat any `--device`
override. Resume checks the task and reference IDs, effective configuration,
learner source digest and runtime, including PyTorch build and thread count.
Store the entire directory. Only load trusted checkpoints. The runner reads
tensor weights and primitive metadata with `weights_only=True`, verifies
parameter fingerprints and derives future streams from the generation.
It writes metrics before atomically publishing each checkpoint. An
interrupted generation restarts from the last published checkpoint.
Use a single writer per directory. External task code and data must be
archived separately by their author.

## Benchmark and limitations

Cue Duel draws two independent uniform binary cues per round for eight
rounds. Each player sees only its own cue as two features. Matching earns
one point. Reward is the round point difference and fitness is the final
difference divided by eight. Uniform and constant-zero references each
score half a point per round in expectation. Perfect copying has expected
fitness +0.5 against either reference. A finite sample can exceed +0.5.
The exact policy accuracy is the average probability of choosing the
correct index over the two possible inputs.

Run `python benchmarks/erl.py runs/cue` on a completed example. It computes
accuracy from the initial and final weights, sums budgets, and compares
five serial and five two-worker runs of the same validation suite after
a warm-up. These extra measurements are outside the training budget.

### Recorded run

The supplied seed 42 configuration ran on Windows with Python 3.14.0,
PyTorch 2.11.0+cu128, NumPy 2.5.5 and six PyTorch CPU threads. Separate
processes ran the same eight generations with one collection worker.
The initial population averaged 54.48% accuracy and its best member reached
70.96%. Both runs selected `gen-6-0` as the final champion.

| Device | Generation work | Champion accuracy | Test fitness | Validation time, 1 worker | Validation time, 2 workers |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 4.41 s | 98.07% | +0.4629 | 33.2 ms | 40.3 ms |
| NVIDIA GeForce GTX 1660 Ti | 11.67 s | 98.07% | +0.4629 | 111.7 ms | 87.0 ms |

These are single-run generation times and median validation timings for
16 episodes. The small network processes one observation at a time and
returns action probabilities to the host at each decision. That makes
device transfer and synchronization expensive relative to the work per
action. The CPU with one worker was fastest here. To repeat the GPU run
with CUDA-enabled PyTorch, use a fresh output directory.

```sh
python -m gmcs.erl configs/erl.yaml --output runs/cue-gpu --device cuda
python benchmarks/erl.py runs/cue-gpu
```

### Remaining limitations

- The task is symmetric and fixes the candidate in seat zero. A future
  asymmetric task needs paired seat assignments. Here opponents affect
  returns and fitness while the optimal action depends only on the cue.
  This validates learning mechanics without establishing strategic self-play.
- Train, validation and test use fresh instances and different random
  streams of the same distribution. The two possible cues recur by design.
  Future generalization studies need explicit map and opponent partitions.
- Runtime is sensitive to per-action Python dispatch, tensor conversion,
  device synchronization and first-use optimizer initialization. Threads
  help only when the environment releases enough work from the interpreter.
  The runner keeps models and history in memory, copies models for refinement
  and saves every generation. Large tasks may need batching, checkpoint
  retention limits and other changes backed by measurements.
- Exact replay is scoped to a matching software and hardware setup. Floating
  point kernels can differ across devices. The benchmark uses one seed.
  No uncertainty estimate or comparison of GMCS organizations follows from it.
