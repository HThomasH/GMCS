# From 8 to 64 units a team

**Status:** proposal of 30 December 2026, not approved. No training is launched. It replaces the first
preparation of the 16-unit step, which only enlarged the map.

Sizes are 8, 16, 32 and 64 units a team. The user chose powers of two and dropped 80 units.

## What the measures show

Scripted squad teams played both sides on a scratch copy of the simulator that accepts 128 units and
128 × 128 maps. That copy passes the simulator and reference game tests. Each row has 2 to 40 games,
the fewest at 64 units, so read large differences only. Trained networks can fight differently: check each point again with the pilots.
Scripts and raw outputs are in `runs/scaling-study/`, outside source control.

### One starting point makes one brawl

The first idea was to enlarge the island and place the whole team around one point. The number of units
grows, but not the problem to solve: everyone meets in the same place.

| Setting | Enemies seen by one unit | Enemies seen by its team | Ratio | Ships alive at the end |
| --- | ---: | ---: | ---: | ---: |
| 8 units, current map | 1.3 | 4.7 | 3.5 | 6% |
| 16 units, enlarged map, one start | 2.6 | 9.6 | 3.7 | 40% |
| 64 units, enlarged map, one start | 2.6 | 20.4 | 8.0 | 81% |
| 16 units, new map, groups | 1.3 | 8.5 | 6.6 | 16% |
| 32 units, new map, groups | 1.2 | 13.4 | 10.9 | 18% |
| 64 units, new map, groups | 1.6 | 24.2 | 15.2 | 19% |

Sightings are averaged every 10 ticks while a team sees an enemy, until half of the units are lost.
The ratio is what centralized control knows beyond one unit. With one start it hardly changes from 8 to 16
units, so that comparison would have said little about size. With groups it grows at each step while the
situation of one unit stays the same. This is the wanted experiment.

### Density

| 16 units a team on | Cells per unit | Enemies seen by one unit | First hit (tick) | Fights at once |
| --- | ---: | ---: | ---: | ---: |
| 32 × 32 | 32 | 2.7 | 10 | 2.0 |
| 45 × 45 | 63 | 2.6 | 15 | 1.3 |
| 64 × 64 | 128 | 1.5 | 20 | 1.2 |

Keep about 64 cells per unit. Twice as dense, units crowd and see most enemies anyway. Twice as sparse,
units wander: with 8 units on 45 × 45, 62% of the games were not over after 1,500 ticks. Constant density
also keeps the local fight equal, so only size changes. How units are spread matters more
than the average density.

### Composition

Damage share of tanks, ships and drones is 42%, 47% and 11% with 8 units. With one start at 64 units
it becomes 60%, 22% and 18%: the coast is too far from the fight. With groups and inlets it is 37%, 47% and 15%.
Ships were misplaced, not too many.

| Group, repeated 4 times | Damage share, tanks / ships / drones | Kill share |
| --- | --- | --- |
| **4 tanks, 2 ships, 2 drones** | 33 / 47 / 20% | 45 / 27 / 28% |
| 5, 1, 2 | 52 / 27 / 22% | 59 / 16 / 25% |
| 4, 1, 3 | 37 / 26 / 37% | 42 / 14 / 43% |
| 3, 2, 3 | 27 / 46 / 27% | 35 / 28 / 37% |

Keep 4, 2 and 2. Tanks take ground and make most kills, ships support from the coast with
their longer range, drones scout. No type is useless and none decides alone. The same group at every
size also avoids mixing two causes, size and composition. An army of 64 is then eight combined groups.

In unequal matches with equal points, armies made only of ships beat the usual team by about 0.3, because
tanks cannot reach them offshore. Both teams always have the same composition, so this does not bias the
comparison, but composition must not become a free choice under the current scoring.

### Duration

Half of the losses happen within 40 to 80 ticks at every size. The end takes longer, because the survivors
have to find each other.

| Units | 95% of losses, median / 90th percentile | Same winner at the limit as at 3,000 ticks |
| --- | ---: | --- |
| 8, squad rules | 93 / 207 | 360 ticks: 100% |
| 8, trained networks 56, 60, 61 | 371 / 1,174 | 360 ticks: 88%, 720 ticks: 96% |
| 16 | 294 / 495 | 506 ticks: 100%, 360 ticks: 88% |
| 32 | 367 / 439 | 500 ticks: 100% |
| 64 | 591 / 906 | 720 ticks: 100% |

Trained networks are more careful and need several times longer than the rules. The limit must grow with
the map and leave room for this: 360, 720, 1,080 and 1,440 ticks, or 3, 6, 9 and 12 minutes of
battle. Networks could still use the clock to protect a lead, so the pilots must report the share of games that
reach the limit.

With 8 units, 360 ticks is short for trained networks: in these 24 games the winner would change in 12%. The
user then asked to lengthen the games with 8 units too. The 8-unit campaign now uses 720 ticks. Larger maps scale
this limit with their side: 1,020, 1,440 and 2,040 ticks.

## Proposed design

| Units a team | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: |
| Tanks, ships, drones | 4, 2, 2 | 8, 4, 4 | 16, 8, 8 | 32, 16, 16 |
| Groups of 4, 2, 2 | 1 | 2 abreast | 2 ahead, 2 behind | 4 ahead, 4 behind |
| Map | 32 × 32 | 45 × 45 | 64 × 64 | 90 × 90 |
| Land within ship range of water | 64% | 67% | 54% | 45% |
| Limit, ticks (minutes) | 360 (3) | 720 (6) | 1,080 (9) | 1,440 (12) |

- **Maps.** Draft maps are `configs/front_16.yaml`, `front_32.yaml` and `front_64.yaml`. Enlarging the island also
  widened its passes, from 3 or 4 cells to 9 or 12 at 90 × 90, for a weapon range of 3 or 4. A
  pass that no unit can hold is no longer a pass. The drafts keep mountains and most passes at their
  original size and add more of them. Inlets bring ships near the inland fights. This choice rests on
  tactical reasoning: under the squad rules, the maps alone changed little and groups changed most.
- **Groups.** Each group starts around one anchor. Rows and columns for team 0: 16 units, (35, 13) and (35, 31).
  32 units, (47, 14), (47, 49), (56, 24), (56, 40). 64 units, (61, 14), (61, 75), (66, 34), (66, 55), (70, 18),
  (70, 71), (78, 30), (78, 59). Team 1 is rotated. Example: at 16 units, one group on each
  flank. A commander can hold one flank and gather on the other. An independent unit
  cannot know that the other flank needs help. The game rules already allow explicit starting positions.
- **Groups are not chiefs.** They only set where units start. Nobody commands a group.

## Work needed

1. **16 units.** Let a profile give the group anchors, then move the two `campaign16` profiles to the draft map
   and 720 ticks. The simulator already accepts this size.
2. **32 and 64 units.** Raise the limits of the simulator, now 16 units a team and 64 × 64 cells. The scratch copy
   shows that this is a small change. A network now has one entry per unit: at 64 units it would have 1,744
   inputs and 82 orders. Keeping only the nearest units would remove what centralized control knows
   more, so the network needs to summarize any number of units. This is the main design work left.
3. **Learning horizon.** With `gamma: 0.98`, a reward 100 ticks away counts for 13%. Crossing 57 cells
   by tank takes 114 ticks. The pilots should compare 0.98 with a value scaled to the map, about 0.986 at 16 units,
   0.99 at 32 and 0.993 at 64, the same for both systems.
4. **Cost.** From 8 to 16 units, a generation took 2.9 to 3.6 times as long, with 506 ticks. If each step costs about as
   much, a campaign of 16 networks takes about 15 to 20 hours at 16 units, two to three days at 32 and
   more than a week at 64 on the current machine. The last two are extrapolations.
