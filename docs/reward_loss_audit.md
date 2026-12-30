# Reward and loss audit

> **History.** This experiment ran on the former Python engine. Its code, profiles and commands
> are in [commit `bd62768`](https://github.com/HThomasH/GMCS/tree/bd62768).

This audit describes the current implementation and recorded diagnostics.
It changes no rules, coefficients, settings or archived weights. Sources are
[scoring](https://github.com/HThomasH/GMCS/blob/bd62768/src/gmcs/scoring.py), [reward](https://github.com/HThomasH/GMCS/blob/bd62768/src/gmcs/rewards.py),
[collection](../src/gmcs/individual/matches.py),
[head batching](../src/gmcs/individual/training.py) and
[PPO](../src/gmcs/erl/ppo.py).

## Score, immediate reward and future return

Let P_t be a team's surviving point value and Q_t its opponent's. The
approved composition starts with 24 points per team, 48 combined.

```text
S_t = (P_t - Q_t) / 48
r_t = S_(t+1) - S_t
G_t = sum_k gamma^k r_(t+k)
gamma = 1 implies G_t = S_final - S_t
```

An enemy unit worth three points destroyed without a simultaneous allied
loss gives +3/48. Nonlethal hits do not change score. Equal simultaneous
point losses can cancel. A zero immediate reward does not imply a zero
future return. Tail rewards after a unit's last choice are included in its
earlier returns, with episode and unit-instance boundaries kept separate.

The audit of all 144 FIXED-EVAL inference matches verified that reward sums
equal terminal minus initial score within 1e-12. Of those matches, 94 had
no reward at all. Across 17,280 candidate-team ticks, 274 had nonzero immediate
reward while 4,073 had nonzero future return. These counts are per team tick,
not duplicated across units or heads. They are inference diagnostics and
are not the pilot's training distribution. The pilot had 341/14,358 PPO
collection ticks with nonzero immediate reward.

## Independent actor and critic objectives

Each unit type has independent goal and execution actor-critics. For each
head, behavior values and probabilities are fixed from the fresh rollout.
Authorized masked actions determine probabilities. With rho denoting the
current probability divided by its behavior probability, the implemented loss is

```text
A_t = G_t - V_old(observation_t)
L_actor = -mean(min(rho_t A_t, clip(rho_t, 0.8, 1.2) A_t))
L_value = mean((V_current(observation_t) - G_t)^2)
L_total = L_actor + 0.5 L_value
```

This actor term follows the PPO-Clip objective in
[Spinning Up](https://spinningup.openai.com/en/latest/algorithms/ppo.html) and
the [PPO paper](https://arxiv.org/abs/1707.06347). Positive advantage caps the
benefit of probability increases above ratio 1.2. Negative advantage caps
the benefit of decreases below 0.8. The implementation uses full batches,
Monte Carlo returns, no advantage normalization and no entropy term.

Each head receives its own update and loss. Global gradient norm within that
head is limited to 0.5. Adam is recreated for each refinement, without
persistent moments. Recorded losses come from the forward pass before the
last optimizer step, not a fresh evaluation of final weights. All 90 pilot
head reports satisfy the weighted sum identity above.

Goal and execution decisions share the team's reward but have different
observations, behavior values and advantages. Loss averages weight sampled
decisions, not matches equally. This is shared credit, not a demonstration
that each sampled action caused the outcome. A forced single legal action
has probability one and zero actor-policy gradient, but still requires
collection and critic computation. Zero return can still produce nonzero
advantage or critic error when value predictions are nonzero.

PPO minimizes these training losses. Selection fitness ranks candidates by
mean terminal score on separate common trials. A smaller loss alone is not
evidence of better fitness or held-out behavior. The observations above do
not identify a causal explanation for the pilot result or justify arbitrary
reward shaping or coefficient changes.

## Device measurements and validation

The three scripts cited below were removed after use and remain in commit 876b118.
Measured records are `runs/device-audit/results.json`. Reproduce from that commit in a new
directory with `python benchmarks/individual_device.py --output runs/device-audit-new`.
Single-observation CPU-I/O forward latency was 0.130 ms on CPU and 0.676 ms
on CUDA. At batch 4096 with resident tensors, CPU was 1.290 ms and CUDA
0.839 ms. CUDA was faster only at that resident batch size among the tested
cases. At 4096 with CPU I/O, CUDA was slower (3.388 versus 1.375 ms).
Median complete measured PPO refinement was 0.228 s CPU versus 0.279 s CUDA.
The paired collection comparison took 11.81 s CPU versus 13.42 s CUDA with
identical scores, action counts and rewards. PPO timings above summarize
three repetitions. These are local workload measurements, not a general
device ranking. Do not force CUDA based on availability alone. Source weights
remained unchanged.

[Analytical tests](../tests/test_erl_ppo.py) verify clipping on both sides
for both advantage signs, actor/critic/total losses, logit direction, forced
masks, discounted tails and independent trajectory boundaries. All 14 PPO
tests and targeted Ruff passed. The full verification passed 418 tests and
seven subtests, with Ruff passing.

## Replay of the real generation-one batch

`runs/ppo-audit/audit.json` records seed 42 generation one, eight matches,
960 team ticks and 19 nonzero immediate rewards. Independent return and loss
recalculation reproduced the exact refined PPO candidate fingerprint. This
audit changed no archived candidate or setting. Reproduction requires the
same learner source as the pilot and a new output directory, from commit 876b118.

```sh
python scripts/audit_individual_ppo.py --pilot runs/erl-pilot --output runs/ppo-audit-new
python scripts/critic_initialization.py --input runs/ppo-audit-new/head-samples.npz --output runs/critic-init-new --seed 42
```

The table compares mean squared return-prediction error against a zero
predictor. After means a fresh evaluation after both optimizer steps, distinct
from the logged loss before the last step.

| Head | Zero predictor | Critic before | Critic after two steps |
| --- | ---: | ---: | ---: |
| drone/execution | 0.009828 | 0.736793 | 0.099237 |
| drone/goal | 0.009828 | 0.211107 | 0.112333 |
| ship/execution | 0.009768 | 0.128286 | 0.259505 |
| ship/goal | 0.009768 | 0.087537 | 0.168291 |
| tank/execution | 0.009177 | 0.290075 | 0.174839 |
| tank/goal | 0.009177 | 0.917665 | 0.148762 |

All six critics were worse than zero on this batch even after two steps.
Before the first step, the encoder gradient norm from `0.5 * MSE` was
10.2–44.3 times the actor gradient norm. This is not a proportion of the
eventual Adam parameter update. After two steps, 43.6% of tank/goal sampled
ratios were outside the clipping interval and full-distribution KL was
0.02346. PPO clipping does not enforce a hard ratio or KL constraint, so
these observations are not by themselves an implementation error.

## Last-layer initialization diagnostic

`runs/critic-init/summary.json` records 4,096 Xavier last-layer draws for each
of six critics, 24,576 total. Actor parameters, hidden inputs and return
targets were fixed. None of the 4,096 draws per head beat the zero predictor
on this batch. This is a conditional initialization diagnostic, not a test
of gameplay learning or all possible initializations.

CUDA genuinely accelerated these large matrix batches by 6.79–9.79 times.
Summed per-head median times were 105.83 ms on single-thread CPU versus
13.20 ms on CUDA, including transfers and statistics but excluding startup
and matrix generation. This does not contradict the slower small-call CUDA
collection and PPO measurements above.

A future paired ablation on one fixed map could initialize only the final
value layer to zero, leaving actor parameters unchanged. It remains a
proposal, with no new setting applied or experiment launched. These
diagnostics establish no improvement in match performance and no causal
explanation of the completed pilot's results.
