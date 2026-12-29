# Squad policy

`gmcs.squad_policy.SquadPolicy` is a stronger scripted AI that stays easy to explain. It is the
unchanged [tactical policy](tactical_policy.md) plus two movement rules:

1. **A drone steps back while its gun reloads.** It moves away from the nearest visible
   enemy, then returns to shoot.
2. **A tank that sees an enemy out of range drives straight at it.** The tactical policy
   looks for a safer firing position first, which takes longer.

For example, a drone at (6, 6) that has just fired at an enemy at (6, 4) steps to (5, 7). A tank
at (6, 6) that sees an enemy at (6, 2), beyond its range of 3 cells, steps to (6, 5).

The rules never replace a shot. Ships always follow the tactical policy. Each unit uses only
its own report, and units do not communicate. The user approved the search for simple
rules on 29 December 2026, then approved this policy as the base for
[PPO training](individual_tactical_ppo.md#training-from-the-squad-policy-protocol).

## Results

Scores on Les Trois Passes with revision 11. Each cell is 48 seeds from both seats,
96 games. Opponents 42 to 45 are the networks of the [long PPO run](individual_tactical_ppo.md).

| Opponent | Tactical policy | Squad policy (SE) | Squad wins / draws / losses |
| --- | ---: | ---: | --- |
| Tactical policy | 0 | **+0.174** (0.009) | 95 / 0 / 1 |
| Pursuit policy | +0.312 | +0.320 (0.013) | 92 / 1 / 3 |
| Network 42 | -0.166 | +0.046 (0.017) | 52 / 5 / 39 |
| Network 43 | -0.154 | +0.170 (0.014) | 82 / 2 / 12 |
| Network 44 | -0.293 | +0.066 (0.016) | 65 / 1 / 30 |
| Network 45 | -0.301 | -0.067 (0.018) | 30 / 7 / 59 |

The tactical policy's scores against the networks use seeds 20000 to 20047. All other scores use seeds
40000 to 40047. The networks were trained to beat the tactical policy, not this one.

```bash
python scripts/evaluate_squad_policy.py --first-seed 40000 --output runs/squad/evaluation.json
```

Add `--networks ai44=PATH` and list `ai44` in `--opponents` to play a frozen network.

## How the rules were chosen

- **Screen.** 126 one-line rules of the form "this unit type, in this situation, makes this
  maneuver" each played 48 games against the tactical policy.
- **Several opponents.** The best were combined and tested against the tactical and pursuit
  policies, other rule sets and network 44, always on new seeds.
- **Removal.** Each rule was then removed in turn. Two that had looked useful were
  dropped: lone ships waiting for each other, and tanks stepping back while reloading. The
  first cost points against pursuit. Without them the policy is simpler and at least as good.
- **Selection effect.** The final two versions were compared on the seeds of the table
  above, so a small part of the score may be luck. The gap to zero is far larger.

Ideas that did not help include shooting the weakest visible target, keeping drones near
tanks, bringing the ships together at the start and retreating when outnumbered.

Everything was measured on one map. The rules may need new tests on another.
