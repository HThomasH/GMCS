# Trained tactical doctrine

The goal is an AI that starts as the scripted [tactical policy](tactical_policy.md)
and becomes better than it through training. The tactical policy replaces contact
pursuit as both the starting behavior and the reference opponent. Pursuit moves at
random when it sees no enemy, so its trained descendants explored poorly.

## Why not a neural correction of each action

The first attempt applied the [rule residual](individual_rule_residual.md) network to
tactical proposals. It was measured before any training and then removed.

- With 48 training games per exploration rate, policy gradients computed on separate
  fixtures did not agree beyond chance. This held for the team score, damage, individual
  damage credit and three discount factors. A changed action is rarely decisive among
  thousands, so the update would mostly follow noise.
- Random changes to the network's output weights only weakened it: -0.07 on average
  with small changes (std 0.3), -0.34 with larger ones (std 1.0). Eight networks were
  tried at each size on six paired fixtures.
- Hand-written changes to whole tactical choices had large effects. Each row is ten
  paired fixtures, 20 games, against the unchanged tactical policy.

| Change | Mean score (SE) | Wins / draws / losses |
| --- | ---: | ---: |
| Explore more slowly until an ally is within 3 cells | **+0.204 (0.029)** | 19 / 1 / 0 |
| Slow down drones while exploring | +0.065 (0.026) | 13 / 3 / 4 |
| Do not chase visible enemies | +0.031 (0.022) | 15 / 0 / 5 |
| Shoot the weakest visible target | -0.006 (0.018) | 9 / 1 / 10 |
| Shoot instead of retreating | -0.064 (0.034) | 5 / 1 / 14 |
| Wait at the start for 60 ticks | -0.203 (0.040) | 3 / 0 / 17 |
| Wait until contact | -0.271 (0.035) | 1 / 0 / 19 |

The learning signal is in coordination, so training now adjusts tactical choices.
These trials also informed the list of trainable values below. A trained result
therefore combines this prior knowledge with the search.

## What training changes

`Doctrine` in `gmcs.tactical_policy` holds nine values. Tanks, ships and drones each
have their own, for 27 trained values. Defaults reproduce the scripted policy exactly,
including its random stream.

| Value | Range | Default | Meaning |
| --- | --- | ---: | --- |
| `regroup` | 0 to 0.95 | 0 | Probability of waiting when too few allies are near |
| `group_size` | 1 to 4 | 1 | Rounded number of nearby visible allies wanted |
| `group_radius` | 1.5 to 6 | 3 | Distance that counts as near, in cells |
| `pace` | 0 to 0.95 | 0 | Probability of waiting at any time |
| `patience` | 0 to 360 | 200 | Tick at which both kinds of waiting end |
| `spacing` | -3 to 3 | 1 | Avoid (positive) or approach (negative) allies |
| `advance` | 0 to 3 | 1 | Weight of progress toward the opposing side |
| `caution` | 0 to 3 | 1 | Multiplier on estimated danger before retreating |
| `restraint` | 0 to 1 | 0 | Probability of holding instead of chasing |

Waiting, spacing and advance apply only while a unit explores with no enemy, recent
sighting or incoming fire. For example, a lone tank with `regroup: 0.95` waits on most
ticks and moves again once an ally is visible within `group_radius`. Every value uses
only the unit's authorized report. Units send no messages.

Each generation samples 16 rosters around the current mean and always includes the mean
itself. All rosters play the same fixtures from both seats: three against the scripted
policy and one against a recent mean of the same run. The mean and the spread move 70%
of the way toward the four best rosters. Selection uses the reported match score. The
final mean is the result, never the luckiest sample.

```bash
python -m gmcs.doctrine_training configs/doctrine_rev11.yaml --seed 42 --output runs/doctrine/seed-42
python scripts/evaluate_doctrine.py configs/doctrine_rev11.yaml runs/doctrine/seed-42 --output runs/doctrine/evaluation/seed-42.json
```

A run writes one JSON file per generation and continues with `--resume`. It needs
neither PyTorch nor a GPU.

## Pilot protocol

This protocol was fixed before launch on 28 December 2026. Roots 42 to 45 each train
for 12 generations, 1,536 games. The final mean then plays new fixtures, set 1: 48
against the scripted tactical policy and 16 against pursuit, each from both seats.

- **Primary result:** mean score against the scripted tactical policy, which is level
  with itself at zero. A root succeeds if its mean exceeds two standard errors and both
  seats are positive.
- **Method:** call it consistent if all four roots succeed.
- **Secondary:** the score against pursuit must not fall below the scripted policy's,
  which would suggest a narrow counter to one opponent.

All games use one fixed map, so the pilot does not measure transfer to other maps.
