# Exploratory army sizing on Les Trois Passes

> **History.** This experiment ran on the former Python engine. Its code, profiles and commands
> are in [commit `bd62768`](https://github.com/HThomasH/GMCS/tree/bd62768).

The [map](../configs/les_trois_passes.yaml) is approved. A force of four tanks,
two ships and two drones per side with 120 ticks at 0.5 seconds per tick
(maximum 60 seconds) was approved on 12 December 2026 after the diagnostics
below. The fixed configuration uses [units_fixed.yaml](https://github.com/HThomasH/GMCS/blob/bd62768/configs/units_fixed.yaml)
with unchanged unit statistics. Version 1 and game rules are unchanged.

## Protocol and records

The benchmark ran 48 reference-policy matches
in 94.18 seconds of wall time with three workers. Each composition had 12
matches: seeds 11, 22 and 33 crossed with rule/rule, random/random, rule/random
and random/rule. All agents were autonomous, using authorized unit reports and
no communication. Training budget was zero. Deployment was automatic on the
same fixed map. Labelled seed derivation preserves actor streams across mixed
seat swaps and common type ordinals across compositions.

The four horizons are prefixes of the same games: 40/80/120/160 ticks at
0.5 seconds per tick, or 20/40/60/80 seconds. Early terminal states carry
forward. These are not four independent campaigns. Local ignored records are
`runs/army-sizing/summary.csv` and `runs/army-sizing/plan.json`, with archived
inputs, source, runtime versions and per-match traces. The script was removed after
use. To reproduce, check out commit 876b118 and use a fresh directory.

```sh
python benchmarks/army_sizing.py --seeds 11 22 33 --workers 3 --output runs/army-sizing-new
```

## Results

Composition is tanks/ships/drones per side. Score-change counts below count
ticks whose team-zero score changed, once per match rather than once per team
or unit type. Combat without score change contributes zero.

| Composition | 20 s | 40 s | 60 s | 80 s |
| --- | ---: | ---: | ---: | ---: |
| 2/1/1 | 5 | 13 | 14 | 19 |
| 3/2/1 | 6 | 21 | 26 | 27 |
| 4/2/2 | 17 | 41 | 45 | 47 |
| 5/3/2 | 34 | 67 | 72 | 74 |

At 60 seconds, each row covers 12 match prefixes. Hits by all three types
means at least one successful hit from each type across both teams.

| Composition | Matches with score change | With destruction | With hits by all types | Blocked move proposals | Summed worker time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2/1/1 | 6 | 9 | 6 | 0.7% | 27.4 s |
| 3/2/1 | 6 | 9 | 9 | 4.9% | 42.8 s |
| 4/2/2 | 7 | 10 | 9 | 7.9% | 71.9 s |
| 5/3/2 | 7 | 9 | 9 | 9.0% | 90.1 s |

Blocked moves are unsuccessful movement proposals divided by move proposals.
Times sum one cumulative worker measurement per match prefix. Concurrent
worker times are not wall time and do not estimate neural training cost.

With 4/2/2, rule/rule ended in mutual elimination at tick 54 for all three
seeds while reward stayed zero. Mixed-policy matches supplied 44 of its 45
score-changing ticks at 60 seconds. Only 1/12 matches had a tank visit a
lateral passage and 1/12 had a ship visit a bay proxy. A passage visit means
an active tank occupied row 15 or 16, with columns 8–10 (west), 14–17 (center)
or 21–23 (east). It does not prove a complete crossing. A bay visit means a
ship occupied WATER in rows 10–21 and columns 4–7 (west) or 24–27 (east).
These are geometric masks, not complete definitions of tactical route use.

## Interpretation and next step

The approved 4/2/2, 60-second choice retains 45 of 47 observed score
changes at 80 seconds, while using less worker time than 5/3/2. This is a
limited exploratory justification. Only three seeds were used, army size and type
proportions both varied, and reference behavior strongly shapes the result.
Hits and destruction are not equivalent to nonzero training reward. No
learning improvement or learned-policy timing follows from this benchmark.

The separate CPU integration smoke in `runs/les-trois-passes-check/` used
seed 42, one generation, 2/1/1 and 20 seconds. Its 16 fixed-map matches
comprised four rollout matches and 12 fitness matches. All 16 had no score
variation, with zero rewarded ticks out of 160 rollout ticks. Six additional
validation matches used other maps. This verifies integration, not learning.

## Neural startup diagnostic

The recorded diagnostic is in `runs/army-sizing-neural/diagnostic.py`,
`parameters.json`, `results.json` and `summary.json`. It used Stage 12 on CPU
with one thread, initialization seed 42, rollout seeds 11 and 22, and both
seats. Candidate `init-0` faced `init-1` or the rule-based reference for 120
ticks. No optimizer ran and weights remained unchanged.

| Composition | Matches | Compute time | Reward-changing ticks at 20/40/60 s | Candidate ATTACK proposals | ATTACK in self-play |
| --- | ---: | ---: | --- | ---: | ---: |
| 4/2/2 | 8 | 40.72 s | 5 / 20 / 21 | 50 | 1 |
| 5/3/2 | 8 | 51.01 s | 12 / 25 / 28 | 58 | 4 |

Across both compositions, none of eight network-versus-network matches had
score variation. All eight matches against the rule reference had score
variation and ended in losses for `init-0`. ATTACK counts are proposals,
not hits. Larger armies change encoder capacity and model size as well as
the simulated force. Two rollout seeds and one initialization give a startup
diagnostic, not an estimate of learning performance or full training cost.

The 4/2/2, 60-second choice is now approved. Include
rule-reference opponents from the start of the future pilot alongside
self-play and compare multiple seeds. The ERL budget in `individual_fixed.yaml`
remains provisional. The separate [852-match pilot](individual.md#approved-erl-pilot)
is now approved, with no learning results reported yet. Use a new output directory for the approved
army and duration, without resuming incompatible old checkpoints. The
integration checks reported 332 tests and seven subtests passing, with Ruff
and package build passing. See [Stage 12](individual.md).
