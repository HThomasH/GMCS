# Reinforcement learning on the tactical policy

The goal is an AI that starts as the simple [tactical policy](tactical_policy.md) and
becomes better than it through reinforcement learning. The tactical policy itself is
unchanged. Profile version 6 adds a neural network around it.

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

- **Against pursuit there is no progress.** With 16 seeds per root, the change from the
  untrained AI is -0.087 (SE 0.031), +0.048 (0.035), +0.005 (0.032) and -0.063 (0.047) for
  roots 42 to 45. Root 42 is worse by more than two standard errors. All four still beat
  pursuit, as they did before training.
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
