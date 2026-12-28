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
