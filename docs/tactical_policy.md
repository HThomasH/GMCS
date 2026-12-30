# Tactical reference policy

The tactical policy (`Brain("tactical")`) is a scripted, autonomous policy written for
revision 10. Each unit has a private visit history and a current objective.
Its inputs are the authorized report, legal action mask, public static unit
catalog and caller-owned random stream.

- **Explore.** Pick a reachable waypoint using recent visibility, progress
  across the map and the positions of currently visible allies. The opposing
  deployment is an initial direction. Once observed, unobserved areas take
  priority over previously visited areas. Keep the
  waypoint until arrival or two blocked attempts. Movement uses the terrain
  and diagonal restrictions for the unit type.
- **Engage.** Keep a current target where possible and look for a reachable
  firing position, accounting for range, sight, approach heading and exposure.
  Among nearby firing positions, prefer those with less exposure and more
  distance from the target.
- **Recover contact.** Check the last reported position for up to eight
  ticks after a sighting. The bearing of incoming fire can also prompt a pivot
  and a short search in that direction. Only currently visible legal targets
  can be attacked.
- **Choose an action.** Prioritize a shot that can destroy a target. If
  visible enemies could destroy the unit from their reported positions and
  headings, prefer a legal move that reduces exposure. Otherwise take a legal
  shot or, while waiting for one, reposition if a safer cell preserves a shot.
  Keep the current position when it already provides a favorable angle.

The exposure estimate assumes a visible enemy could shoot. Enemy cooldowns
and future movements are unknown. Search age, waypoint radius and the
replanning limit are policy choices. They do not enter the game rules.

## Reproduce the comparison

The script was removed with the Python engine and stays in
[commit `bd62768`](https://github.com/HThomasH/GMCS/tree/bd62768). There, from the
project directory in PowerShell, use a fresh output directory.

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_tactical_policy.py --output runs/tactical-policy-next
```

For seeds 42–44, the runner compares both sides using pursuit, both sides
using tactics and mixed matches with tactics in each seat. The scenario,
rules, catalog and random stream assignments stay paired. A fresh policy
instance is created for every unit in every match. The seed 42 runs include
standalone HTML replays, frame data and authoritative action traces.

The prior symmetric pursuit run supplies two decision checks. At decision
tick 158, tank 1 keeps the last reported position as a search goal. At
decision tick 218, tank 0 moves north, causing tank 10's scheduled shot to
resolve outside its range. Tank 0 keeps its 45 HP in that one-transition
check. The evaluation reports complete match outcomes separately.

## Measured results

The final records are in `runs/tactical-policy-verified/`. The initial
exploration prototype kept attracting survivors toward the opposing starting
region even after they had seen it. The final policy uses that attraction
only while the region is unexplored and prioritizes cells it has never
seen over cells it saw a long time ago.

| Seed | Both teams | First sight / first hit | Units with a hit | Ticks without any enemy in view | Duration |
| --- | --- | ---: | ---: | ---: | ---: |
| 42 | Pursuit | 37 / 43 | 11 | 250 | 360 |
| 42 | Tactical | 5 / 8 | 16 | 9 | 79 |
| 43 | Pursuit | 23 / 26 | 13 | 242 | 360 |
| 43 | Tactical | 5 / 8 | 16 | 252 | 360 |
| 44 | Pursuit | 52 / 55 | 7 | 315 | 360 |
| 44 | Tactical | 5 / 8 | 16 | 118 | 360 |

Across the six mixed matches, the tactical side won five and lost one,
with a mean normalized score of +0.204861. These are exploratory
measurements on a single map and three seeds. In seed 43 the tactical
teams reacquired contact late in the game and still spent 252 ticks with
no enemies in view. Shorter episodes also reduce the number of quiet
ticks being counted.

The seed 42 symmetric tactical replay ends in an elimination at tick 79
with fifteen units destroyed. All four saved action traces reproduce
their display states and scores. The earlier symmetric pursuit action
trace replays byte for byte in the pursuit control. The HTML replay
initializes in Chrome. The full verification passed 465 tests and seven
subtests, Ruff, source and wheel builds and the headless example.
