# Reinforcement learning on the tactical policy

The goal is an AI that starts as the simple [tactical policy](tactical_policy.md) and
becomes better than it through reinforcement learning. The tactical policy itself is
unchanged. Profile version 6 adds a neural network around it.

| Run | Base | Roots | Outcome |
| --- | --- | --- | --- |
| [Pilot](#results), 24 updates | Tactical | 42 to 45 | Level with its base |
| [Longer run](#longer-training-results), 160 updates | Tactical | 42 to 45 | Beats its base, weaker against pursuit |
| [Squad run](#training-from-the-squad-policy-protocol), 240 updates | [Squad](squad_policy.md) | 50 to 53 | Beats its base, only a tie against network 45 |
| [Ten times longer](#ten-times-longer-from-the-squad-policy-protocol), 2,400 updates | Squad | 54 to 57 | Beats its base by more, not every trained network |
| [More opponents](#more-opponents-and-pursuit-games-protocol), 2,400 updates | Squad | 58 to 61 | Root 60 meets every criterion, confirmed twice. The other three do not |

## Design

Tanks, ships and drones each have one network, trained with PPO. A unit's network reads
that unit's authorized report and picks a maneuver for up to eight ticks, or four seconds:

| Maneuver | Movement while it lasts |
| --- | --- |
| `follow` | Whatever the tactical policy decides |
| `wait` | Stay in place |
| `advance` | Take the route toward the opposing side |
| `regroup` | Step toward the nearest visible ally |
| `approach` | Step toward the nearest visible enemy |
| `retreat` | Step away from the nearest visible enemy |

- Shots always come from the tactical policy. If it wants to fire, the unit fires.
- A new choice is made when the time is up, when enemies appear or disappear from view,
  or when the maneuver is no longer available.
- For example, a tank at (6, 6) with an ally at (6, 9) and an enemy at (6, 2) steps east
  to regroup and west to approach.
- Units do not communicate. The network never sees the tactical policy's private memory.

The menu is designed by hand. When to use each entry is learned. The reward is the team's
score change.

At the start, 80% of each choice goes to `follow` and 20% is spread evenly over every
available maneuver, `follow` included. The network's output layers start at zero, so
training alone moves it away from this. This exploration is costly: the untrained AI scores
about -0.12 against the pure tactical policy (192 games). Training must first recover
that loss, then go beyond zero.

## Learning signal before training

For 192 games of the untrained AI, policy gradients from separate fixtures were compared
with random sign flips. The table gives their agreement in standard deviations.

| Choice being learned | Tank | Ship | Drone |
| --- | ---: | ---: | ---: |
| Every single action, whole-game horizon (48 games) | +0.1 | +1.1 | -0.6 |
| Maneuvers, whole-game horizon | +2.0 | +1.5 | +7.0 |
| Maneuvers, discount 0.9 per choice | **+3.3** | **+2.6** | **+8.5** |

The first row corrected each tactical action, at its better exploration rate of 5%. It
was never trained. Much of the maneuver signal says not to leave the tactical policy at
the wrong time, so it does not promise an improvement over it.

## Pilot protocol

The following was fixed before launch on 28 December 2026.
[`configs/individual_rev11_tactical_ppo.yaml`](../configs/individual_rev11_tactical_ppo.yaml)
trains roots 42 to 45 for 24 PPO updates of 64 games. Half the games are against the
tactical policy, a quarter against the current network and a quarter against a recent one.
The last network then plays new fixtures, set 8: 48 against the tactical policy and 16
against pursuit, each from both seats.

```bash
python -m gmcs.individual configs/individual_rev11_tactical_ppo.yaml --seed 42 --output runs/tactical-ppo/seed-42
python scripts/evaluate_rule_residual.py configs/individual_rev11_tactical_ppo.yaml runs/tactical-ppo/seed-42 --fixtures tactical=48 pursuit=16 --fixture-set 8 --output runs/tactical-ppo/evaluation/seed-42.json
```

- **Success for a root:** its mean score against the pure tactical policy exceeds two
  standard errors above zero, and both seats are positive.
- **Consistent method:** all four roots succeed.
- **Learning without success:** the network beats its untrained version by more than two
  standard errors but not the tactical policy. This only shows recovered exploration cost.

All games use one fixed map, so the pilot does not measure transfer to other maps.

## Confirmation protocol for root 43

Root 43 was the only root to meet the success criterion on set 8, and it is the best of
four. The following was fixed before playing any confirmation game. Its final network
plays the unused fixture sets 9 to 12, with 48 seeds each against the tactical policy
from both seats, for 384 new games. The result is confirmed if the mean over the 192
seeds exceeds two standard errors above zero and both seats are positive. Set 8 is not
pooled with these games because it was used to pick the root.

## Results

The pilot does not reach its goal. PPO recovers the cost of exploration and brings the AI
level with the tactical policy, not above it.

Scores on set 8 against the pure tactical policy, 48 seeds per root from both seats:

| Root | Untrained | Final | SE of final | Seat 0 | Seat 1 | Success |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | -0.105 | -0.021 | 0.015 | -0.032 | -0.011 | No |
| 43 | -0.129 | +0.040 | 0.015 | +0.063 | +0.018 | Yes, on this set |
| 44 | -0.126 | -0.007 | 0.016 | +0.013 | -0.028 | No |
| 45 | -0.111 | -0.017 | 0.017 | +0.026 | -0.060 | No |

- **Learning:** all four roots beat their untrained version by more than four standard
  errors, except root 42 at 3.1. This is recovered exploration cost.
- **Confirmation:** root 43 is not confirmed. On sets 9 to 12 it scored +0.014 (SE 0.008,
  192 seeds), below two standard errors: seat 0 +0.023, seat 1 +0.004. It won 188 games,
  drew 35 and lost 161. Its set 8 score was partly the luck of being the best of four.
- **Consistency:** the method is not consistent, with at most one root of four.
- **Against pursuit:** no final roster differs from its untrained version by more than
  two standard errors (16 seeds each).

Two diagnostics were added after seeing these results, both on set 8. The mean of the four
roots over training was -0.118 at the start, -0.059 at generation 8, -0.006 at 16 and
-0.001 at 24. The gain slows near the level of the tactical policy, and this pilot
cannot tell a true plateau from slow progress.

In 40 games per root, the final networks still leave the tactical policy in about 7% to
26% of choices depending on the unit, close to the untrained rate, but at less harmful moments. The clearest
change in root 43 concerns ships. With an enemy in view they retreat in 14% of choices
instead of 2%. With none in view they advance in 17% instead of 5%.

## Longer training protocol

On 28 December 2026 the user approved the same training for about ten hours in total. The
following was fixed before launch.
[`configs/individual_rev11_tactical_ppo_long.yaml`](../configs/individual_rev11_tactical_ppo_long.yaml)
only changes the number of generations, from 24 to 160. Roots 42 to 45 start again from
the untrained network. The final networks play the unused fixture set 13: 96 seeds against
the tactical policy and 16 against pursuit, each from both seats.

```bash
python -m gmcs.individual configs/individual_rev11_tactical_ppo_long.yaml --seed 42 --output runs/tactical-ppo-long/seed-42
python scripts/evaluate_rule_residual.py configs/individual_rev11_tactical_ppo_long.yaml runs/tactical-ppo-long/seed-42 --fixtures tactical=96 pursuit=16 --fixture-set 13 --checkpoints 24 80 --output runs/tactical-ppo-long/evaluation/seed-42.json
```

- **Success** keeps the pilot's definition for a root and for the method.
- **Confirmation:** if one to three roots succeed, the best one must meet the same
  criterion again on sets 14 to 17, with 48 seeds each against the tactical policy.
- **Plateau test:** generation 160 is compared with generation 24 on the same seeds. Training
  still helps after the pilot's length if the mean difference over the four roots exceeds
  two standard errors. Otherwise, more updates of this method are not worth pursuing.

## Longer training results

All four roots succeed, so by the criterion fixed before launch the method is consistent.
The trained AIs clearly beat the tactical policy they started from. No confirmation run was
required.

Scores on set 13 against the pure tactical policy, 96 seeds per root from both seats:

| Root | Untrained | Gen. 24 | Gen. 80 | Gen. 160 | SE | Seat 0 | Seat 1 | Wins / draws / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | -0.109 | -0.002 | +0.130 | +0.144 | 0.009 | +0.220 | +0.068 | 161 / 6 / 25 |
| 43 | -0.133 | +0.001 | +0.176 | +0.163 | 0.015 | +0.278 | +0.049 | 136 / 5 / 51 |
| 44 | -0.123 | +0.018 | +0.268 | +0.293 | 0.009 | +0.321 | +0.265 | 181 / 1 / 10 |
| 45 | -0.139 | -0.001 | +0.226 | +0.321 | 0.009 | +0.304 | +0.337 | 187 / 0 / 5 |

- **Plateau test:** training still helped after generation 24. The mean gain over the four
  roots is +0.226 (SE 0.043). The pilot stopped too early.
- **After generation 80:** the gain is smaller, +0.030 on average, and mostly from root 45.
  This comparison had no fixed criterion.
- **Side of the map:** roots 42 and 43 are much stronger in seat 0. Root 43 wins only 48 of
  its 96 games in seat 1.

### Limits

- **Against pursuit the trained AIs are worse than the tactical policy itself.** On the same
  48 new seeds (set 14), the pure tactical policy scores +0.311 (SE 0.012). The four trained
  AIs score +0.135, +0.196, +0.169 and +0.192, below it by about 0.12 to 0.18. They still win.
  Relative to the untrained AI, whose exploration already costs points, set 13 shows no gain:
  -0.087 (SE 0.031), +0.048 (0.035), +0.005 (0.032) and -0.063 (0.047) for roots 42 to 45.
- Training used the tactical policy in half of the games and self-play in the rest. The
  results show AIs that have learned to beat the tactical policy, not AIs that play better
  against any opponent.
- All games use one fixed map, so transfer to other maps is not measured.

### Behavior

These diagnostics were added after seeing the scores: 40 games per root on set 13, before
and after training. They describe what changed, not which change causes the wins.

- **Not passive:** the final AIs move more than the tactical policy and destroy 7.3 to 7.9
  of its 8 units per game, while losing 2.8 to 5.3. Untrained, they lost 7.4 to 7.8.
- **Ships survive:** the AI loses 0.2 to 1.1 of its 2 ships per game, against 1.9 to 2.0
  before. With an enemy in view, ships choose `approach` in 18% to 50% of choices, up from
  4% to 6%.
- **Drones differ by root:** with an enemy in view, drones of roots 44 and 45 choose
  `retreat` in 22% and 17% of choices, up from 2% to 3%.
- **The tactic remains the base:** `follow` is still the most common choice in almost every
  situation, usually between 50% and 75%.

### The trained AIs against each other

This diagnostic was run on set 14, with 48 seeds from both seats. A positive score favors
the first AI.

| Game | Score | SE | Wins / draws / losses |
| --- | ---: | ---: | --- |
| 44 against 42 | +0.026 | 0.014 | 56 / 6 / 34 |
| 44 against 43 | +0.090 | 0.016 | 67 / 10 / 19 |
| 44 against 45 | +0.092 | 0.015 | 64 / 6 / 26 |
| 45 against 42 | +0.031 | 0.019 | 53 / 2 / 41 |
| 45 against 43 | +0.087 | 0.019 | 62 / 5 / 29 |
| 42 against 43 | +0.024 | 0.016 | 52 / 2 / 42 |

Root 45 has the best score against the tactical policy but loses to root 44. Beating the
tactical policy is therefore a poor measure of general strength.

## Varied opponents: abandoned

A run with more varied opponents from the tactical policy was approved on 29 December 2026, then
paused during its first generation to improve the scripted base first. It has no result. The
[squad policy](squad_policy.md) run below replaces it. Its profile version 7 and its protocol are
in commit e542144, along with roots 46 to 49, which stay unused.

## Training from the squad policy: protocol

The user approved this run on 29 December 2026, before launch. It replaces the abandoned run above.
The goal is an AI that starts as the [squad policy](squad_policy.md) and learns by
reinforcement to beat it, without becoming weaker against others.

[`configs/individual_rev11_squad_ppo.yaml`](../configs/individual_rev11_squad_ppo.yaml) uses
profile version 8. It keeps the network, the maneuvers and the PPO settings of the longer run.
Three things change:

- `base_policy: squad`: the network follows the squad policy until training changes it.
- 240 updates of 64 games, against these opponents:

  | Opponent | Games per update |
  | --- | ---: |
  | Squad policy | 16 |
  | Tactical policy | 8 |
  | Pursuit policy | 8 |
  | Frozen networks of roots 42 and 43 | 16 |
  | Itself, current version | 8 |
  | Itself, one of its last four versions | 8 |

- `simulator: native`: a compiled replica plays the matches (see below).

New roots 50 to 53 start untrained. The networks of roots 44 and 45 never take part in training.

```bash
python -m gmcs.individual configs/individual_rev11_squad_ppo.yaml --seed 50 --output runs/squad-ppo/seed-50
python scripts/evaluate_rule_residual.py configs/individual_rev11_squad_ppo.yaml runs/squad-ppo/seed-50 --fixtures squad=200 tactical=200 pursuit=200 ai44=200 ai45=200 --unseen ai44=runs/tactical-ppo-long/ia-entrainees/seed-44-generation-160.pt ai45=runs/tactical-ppo-long/ia-entrainees/seed-45-generation-160.pt --base --fixture-set 15 --checkpoints 60 120 180 --output runs/squad-ppo/evaluation/seed-50.json
```

Each final network plays fixture set 15, with 200 seeds per opponent from both seats. The squad
policy plays the same games as a reference. A root succeeds if all three hold:

1. It beats the squad policy: mean above two standard errors, both seats positive.
2. It is at least as good as the squad policy against the tactical and pursuit policies: neither
   mean paired difference is below zero by more than two standard errors.
3. It beats the unseen networks 44 and 45: each mean is above two standard errors.

The method is consistent if all four roots succeed. If one to three succeed, the best one must
meet the criterion again on sets 16 and 17. Partial results are reported per criterion.

### Results

Each root trained on 15,360 games in about five minutes. Mean scores on set 15, 400 games per
cell. Standard errors are at most 0.009. The first row is the squad policy on root 50's games.

| Policy | Squad | Tactical | Pursuit | Network 44 | Network 45 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Squad policy (base) | 0 | +0.166 | +0.330 | +0.076 | -0.052 |
| Root 50 | **+0.214** | +0.180 | +0.325 | +0.095 | +0.021 |
| Root 51 | **+0.240** | +0.279 | +0.295 | +0.067 | +0.058 |
| Root 52 | **+0.106** | +0.210 | +0.268 | +0.036 | -0.039 |
| Root 53 | **+0.102** | +0.142 | +0.326 | +0.098 | +0.028 |

- **Beating the base:** all four roots do, from both seats.
- **Not weaker against scripted policies:** roots 50 and 53 hold against pursuit, but root 53
  loses 0.028 against the tactical policy. Roots 51 and 52 lose 0.026 and 0.062 against pursuit.
- **Unseen networks:** roots 50, 51 and 53 beat both. Root 52 loses to network 45.

Only root 50 met every criterion, so the method is not consistent. Root 50 then played sets 16
and 17:

| Set | Squad | Tactical | Pursuit | Network 44 | Network 45 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 | +0.223 | +0.184 | +0.327 | +0.081 | +0.011 (SE 0.009) |
| 17 | +0.217 | +0.180 | +0.325 | +0.097 | -0.004 (SE 0.008) |

**Root 50 is not confirmed.** It ties with network 45 instead of beating it. Every other part of
the criterion holds on both sets. It still does better there than its base, which loses by about 0.055.

## Ten times longer from the squad policy: protocol

The user approved this run on 29 December 2026, before launch. The question is whether more
training gives an AI that beats its base, stays as strong against scripted policies and
beats every network.

[`configs/individual_rev11_squad_ppo_long.yaml`](../configs/individual_rev11_squad_ppo_long.yaml)
changes two things from the previous run: 2,400 updates instead of 240, and networks 44 and 45
join 42 and 43 as frozen opponents. The 16 games against frozen networks are now shared by four.
New roots 54 to 57 start untrained. Networks 50 to 53 never take part in training.

```bash
python -m gmcs.individual configs/individual_rev11_squad_ppo_long.yaml --seed 54 --output runs/squad-ppo-long/seed-54
```

Each final network plays fixture set 18, with 200 seeds per opponent from both seats, against
the squad, tactical and pursuit policies, networks 44 and 45, and the unseen networks 50 to 53.
The squad policy plays the same games as a reference. A root succeeds if all three hold:

1. It beats the squad policy: mean above two standard errors, both seats positive.
2. It is at least as good as the squad policy against the tactical and pursuit policies: neither
   mean paired difference is below zero by more than two standard errors.
3. It beats networks 44, 45, 50, 51, 52 and 53: each mean is above two standard errors.

The final network counts, whatever earlier checkpoints score. Updates 240, 600, 1,200 and 1,800
are also measured to see whether longer training helps. The method is consistent if all four
roots succeed. If one to three succeed, the best one must meet the criterion again on sets 19 and 20.

### Results of the longer run

Each root trained on 153,600 games in about 50 minutes. Mean scores of the final networks on set 18,
400 games per cell. Standard errors are at most 0.009. The first row is the squad policy on root
54's games.

| Policy | Squad | Tactical | Pursuit | 44 | 45 | 50 | 51 | 52 | 53 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Squad policy (base) | 0 | +0.179 | +0.325 | +0.073 | -0.051 | -0.216 | -0.246 | -0.106 | -0.111 |
| Root 54 | **+0.326** | +0.350 | +0.273 | +0.098 | +0.018 | -0.061 | -0.113 | +0.093 | +0.016 |
| Root 55 | **+0.330** | +0.294 | +0.298 | +0.077 | +0.043 | -0.014 | -0.083 | +0.069 | -0.013 |
| Root 56 | **+0.310** | +0.329 | +0.282 | +0.146 | +0.032 | +0.043 | -0.063 | +0.085 | -0.024 |
| Root 57 | **+0.289** | +0.362 | +0.288 | +0.117 | +0.017 | +0.023 | -0.016 | +0.137 | +0.039 |

- **Beating the base:** all four roots do, from both seats. The previous run gave +0.10 to +0.24.
- **Not weaker against scripted policies:** all four gain 0.117 to 0.191 against the tactical policy
  but lose 0.028 to 0.052 against pursuit, more than two standard errors. All fail this part.
- **Beating every network:** none does. Root 57 beats five of six and does not beat network 51.

**No root succeeded, so sets 19 and 20 were not used.** Longer training made the AIs stronger, but
the gain flattens. Mean score against the six networks, by update:

| Root | 240 | 600 | 1,200 | 1,800 | 2,400 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 54 | +0.007 | +0.015 | +0.023 | +0.003 | +0.009 |
| 55 | -0.040 | +0.028 | +0.006 | +0.016 | +0.013 |
| 56 | +0.011 | +0.017 | +0.038 | +0.020 | +0.036 |
| 57 | -0.026 | -0.009 | +0.040 | +0.032 | +0.053 |

Networks 44 and 45 were training opponents here. Networks 50 to 53 were unseen.

## More opponents and pursuit games: protocol

The user approved this run on 29 December 2026, before launch. The ten times longer run left two
weaknesses: it lost some strength against pursuit, and no root beat every network. The question is
whether meeting those opponents in training removes both.

[`configs/individual_rev11_squad_ppo_mix.yaml`](../configs/individual_rev11_squad_ppo_mix.yaml)
changes only the opponents. The length stays 2,400 updates and the scripted policies are unchanged.

| Opponent | Games per update, before | Now |
| --- | ---: | ---: |
| Squad policy | 16 | 8 |
| Tactical policy | 8 | 8 |
| Pursuit policy | 8 | 16 |
| Frozen networks, taking turns | 16, networks 42 to 45 | 16, networks 42 to 45 and 50 to 57 |
| Itself, current version | 8 | 8 |
| Itself, one of its last four versions | 8 | 8 |

New roots 58 to 61 start untrained. The schedule is `varied_mix_v3`. Older configurations keep
`varied_mix_v2` and replay identically.

```bash
python -m gmcs.individual configs/individual_rev11_squad_ppo_mix.yaml --seed 58 --output runs/squad-ppo-mix/seed-58
```

Each final network plays fixture set 19, with 200 seeds per opponent from both seats. The squad
policy plays the same games as a reference. A root succeeds if all three hold:

1. It beats the squad policy: mean above two standard errors, both seats positive.
2. It is at least as good as the squad policy against the tactical and pursuit policies: neither
   mean paired difference is below zero by more than two standard errors.
3. It beats networks 44, 45 and 50 to 57: each mean is above two standard errors.

The final network counts. Updates 240, 600, 1,200 and 1,800 are also measured. The method is
consistent if all four roots succeed. If one to three succeed, the best one must meet the criterion
again on sets 20 and 21.

Every network in criterion 3 is now a training opponent. Success would show that the AI can beat
all known opponents, not that it generalizes to unseen ones.

### Results with more opponents

Each root trained on 153,600 games. Mean scores of the final networks on set 19, 400 games per
cell. Standard errors are at most 0.010. The first row is the squad policy on root 58's games.

| Policy | Squad | Tactical | Pursuit | 44 | 45 | 50 | 51 | 52 | 53 | 54 | 55 | 56 | 57 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Squad policy (base) | 0 | +0.169 | +0.318 | +0.072 | -0.053 | -0.220 | -0.239 | -0.099 | -0.111 | -0.336 | -0.334 | -0.314 | -0.298 |
| Root 58 | +0.129 | +0.377 | +0.269 | +0.032 | +0.035 | +0.033 | -0.090 | +0.100 | +0.074 | +0.088 | +0.114 | +0.007 | +0.024 |
| Root 59 | +0.262 | +0.243 | +0.274 | +0.084 | +0.033 | +0.104 | +0.041 | +0.146 | +0.120 | +0.054 | +0.053 | +0.021 | +0.067 |
| Root 60 | +0.189 | +0.320 | +0.324 | +0.028 | +0.044 | +0.106 | +0.080 | +0.184 | +0.123 | +0.113 | +0.129 | +0.037 | +0.070 |
| Root 61 | +0.298 | +0.332 | +0.329 | -0.007 | +0.053 | +0.137 | +0.070 | +0.219 | +0.192 | +0.141 | +0.106 | +0.123 | -0.038 |

- **Beating the base:** roots 59, 60 and 61 do, from both seats. Root 58 wins on average but is uneven
  between seats: -0.09 from the first and +0.35 from the second. It fails.
- **Not weaker against scripted policies:** all four gain against the tactical policy. Against
  pursuit, the paired difference with the base is root 58 -0.049; root 59 -0.047; root 60 -0.013; root 61 +0.005.
  Roots 60 and 61 pass; roots 58 and 59 fail.
- **Beating every network:** roots 59 and 60 beat all ten. Root 58 loses to network 51 and ties with
  56. Root 61 ties with 44 and loses to 57.

**Root 60 alone succeeds, so the method is not consistent across roots.** It met the criterion
again on both confirmation sets:

| Root 60 | Squad | Tactical | Pursuit | 44 | 45 | 50 | 51 | 52 | 53 | 54 | 55 | 56 | 57 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Set 20 | +0.195 | +0.301 | +0.313 | +0.039 | +0.036 | +0.110 | +0.076 | +0.191 | +0.129 | +0.101 | +0.119 | +0.046 | +0.085 |
| Set 21 | +0.191 | +0.302 | +0.316 | +0.047 | +0.054 | +0.111 | +0.077 | +0.193 | +0.126 | +0.118 | +0.116 | +0.054 | +0.080 |

Over the three sets, 1,200 games per opponent, root 60 wins 1,073 games against the squad policy,
draws 10 and loses 117. It beats the ten networks by +0.038 to +0.189. Against pursuit it wins
1,135, but scores 0.012 less than the base (standard error 0.005). Each set passed alone; together
they suggest a small loss, much smaller than the 0.028 to 0.052 of the previous run.

All these opponents took part in training. These results do not show how root 60 plays against
an unseen one. Fixture sets 19, 20 and 21 are used.

## Compiled simulator

`individual/native.c` repeats the Python game, scripted policies and maneuver networks in C. It
uses the same random streams and tie-breaking, so matches are identical: scores,
rewards, choices, observations and contact metrics. `tests/test_native.py` checks this,
and each training batch is also recomputed with PyTorch. Learning itself still uses PyTorch.
The Python modules remain the definition of the game. Any rule change must be made in both.

| One update of 64 games, one core | Time |
| --- | ---: |
| Longer run | about 195 s |
| Python after removing repeated copies and checks | about 100 s |
| Compiled simulator | 0.6 s |
