# From 8 to 64 units a team

**Status:** on 30 December 2026 the user approved the groups, density, composition and duration, asked for
more mountain chains on the maps, and asked for the work that 32 and 64 units need. That work is done.
The user approved the 16-unit pilot on 30 December 2026.
It [failed its check](centralized_control.md#pilot-result-at-16-units): only one network of four learned enough.
In the [second pilot](centralized_control.md#result-of-the-second-pilot-at-16-units), six of eight did, but centralized control only with a longer horizon.
In the [third pilot](centralized_control.md#result-of-the-third-pilot-at-16-units), all four networks with the longer horizon did.
**The user approved the 16-unit [campaign](centralized_control.md#campaign-plan) on 31 December 2026.
It [finished undecided](centralized_control.md#result-of-the-campaign-at-16-units). The [confirmation](centralized_control.md#result-of-the-confirmation-at-16-units), with sixteen new networks per system,
gave its verdict on 2 January 2027: centralized control is stronger at 16 units. The user then approved the
[pilot at 32 units](centralized_control.md#pilot-at-32-units). No campaign at 32 units and nothing at 64 is approved.**

Sizes are 8, 16, 32 and 64 units a team. The user chose powers of two and dropped 80 units.

## What the measures show

Scripted squad teams played both sides on a scratch copy of the simulator that accepts 128 units and
128 × 128 maps. That copy passes the simulator and reference game tests. Each row has 2 to 40 games,
the fewest at 64 units, so read large differences only. Trained networks can fight differently: check each point again with the pilots.
Scripts and raw outputs are in `runs/scaling-study/`, outside source control. The tables below were measured
on the first draft of the maps. The final maps are measured in [Maps](#maps).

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
the map and leave room for this. Networks could still use the clock to protect a lead, so the pilots
must report the share of games that reach the limit.

With 8 units, 360 ticks is short for trained networks: in these 24 games the winner would change in 12%. The
user then asked to lengthen the games with 8 units too. The 8-unit campaign now uses 720 ticks. Larger maps scale
this limit with their side: 1,020, 1,440 and 2,040 ticks.

## Design

| Units a team | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: |
| Tanks, ships, drones | 4, 2, 2 | 8, 4, 4 | 16, 8, 8 | 32, 16, 16 |
| Groups of 4, 2, 2 | 1 | 2 abreast | 2 ahead, 2 behind | 4 ahead, 4 behind |
| Map | 32 × 32 | 45 × 45 | 64 × 64 | 90 × 90 |
| Limit, ticks (minutes) | 720 (6) | 1,020 (8.5) | 1,440 (12) | 2,040 (17) |

The profiles are `configs/campaign16_*.yaml`, `campaign32_*.yaml` and `campaign64_*.yaml`.

### Groups

Each group starts around one cell, given by `groups` in the profile. The
[game specification](game_specification.md#initial-state) has the exact rule and an example. With 16 units,
one group starts on each flank. A commander can hold one flank and gather on the other. An
independent unit cannot know that the other flank needs help.

**Groups are not chiefs.** They only set where units start. Nobody commands a group.

### Maps

The maps are `configs/front_16.yaml`, `front_32.yaml` and `front_64.yaml`. Mountain chains separate corridors, so
a tank that enters one is committed to it: changing corridor means going around the chain. Passes
between chains stay a few cells wide, for a weapon range of 3 or 4. Inlets and headlands bring ships near
the inland fights.

| | 16 | 32 | 64 |
| --- | ---: | ---: | ---: |
| Tank path compared with open ground, mean | 1.35 | 1.27 | 1.24 |
| Same, on the first draft | 1.07 | 1.06 | 1.09 |
| Paths more than 1.5 times longer | 20% | 17% | 14% |
| Same, on the first draft | 1% | 1% | 4% |
| End of the game, median / 90th percentile | 612 / 1,020 | 921 / 1,440 | 1,032 / 1,838 |
| Games that reach the limit | 38% | 25% | 33% |
| Enemies seen by the team, for one seen by a unit | 6.2 | 10.3 | 22.4 |

Games are played by the squad rules on both sides, a few dozen at most, so these are rough values. These rules do
not use the corridors on purpose: a tank stays about 13 ticks in the same 8 × 8 zone on both
versions of the maps. The chains make a change of corridor expensive. Whether units commit to one is
for the trained networks to show. A quarter to two fifths of the games reach the limit with these rules.

### A network for any number of units

The first network has one input per possible unit. At 64 units it would have 1,744 inputs and 82
orders, and keeping only the nearest units would remove what centralized control knows more.

`policy_schema: 3` replaces it with lists. The same small encoder reads each known enemy, and another each
ally. The network keeps the mean and the maximum of each list, adds what the unit knows about itself,
and scores the 18 fixed orders. Each enemy gets its own score for the order "engage this enemy". Example: a
unit that knows 3 enemies chooses between 21 orders, and between 78 with 60 enemies, with the same weights.
Both systems use the same network. An independent unit only lists what it knows itself.

Training starts from the squad rules as before: the last layers start at zero.

With 8 units, both networks were trained with the same profile and seed for 300 generations. Mean score
against the squad rules in training games, for each group of 50 generations:

| Centralized, seed 1001 | 1–50 | 51–100 | 101–150 | 151–200 | 201–250 | 251–300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed places | −0.12 | −0.15 | −0.14 | −0.11 | −0.08 | −0.02 |
| Lists | −0.13 | −0.09 | +0.03 | +0.09 | +0.12 | +0.12 |

For independent units with the same seed, the last group scores +0.10 with lists and +0.01 with fixed places. The centralized
network with fixed places reached +0.08 after about 600 generations. This is one seed, and training games include exploration. It shows that the new network learns, not by how much it is better.
In 60 separate pairs of games, the network with lists scored +0.10 ± 0.02 against the squad rules.

### From one size to the next

`--start CHECKPOINT` continues from a network of another team size. The network above, trained for 300
generations with 8 units, does not transfer as it is: it scores −0.22 at 16 units and −0.28 at 32 against the
squad rules. Starting from it may still learn faster than starting from the rules. This is not
measured. If it is used, both systems must use it.

## Speed

The simulator avoids repeated path and sight computations, and the learning step of networks with lists runs in C.
Tests check both: games are identical to the recorded ones, and gradients equal those of PyTorch.

| Units a team | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: |
| Matches per generation, half from each side | 64 | 64 | 32 | 16 |
| Choices per generation | 45,000 | 170,000 | 260,000 | 410,000 |
| Seconds per generation, centralized | 1.2 | 5.2 | 13.5 | 37 |
| Seconds per generation, independent | 1.1 | 3.1 | 7.2 | 16 |
| 16 networks, 2,400 generations, 4 cores | 3 hours | 11 hours | 28 hours | 3 days |

Times were measured on one core while other training filled the machine, over one to four generations, with
networks that had just started. They are estimates: the pilots at 16 units took 5.5 seconds on average,
thus about 15 hours for a campaign. The number of matches falls with size because each match gives more
choices.

Reading a quarter of the choices at each optimizer step made a generation 40% shorter with 8 units, but
learning took more generations and nothing was gained overall (one seed). It was not kept.

## Before a campaign

1. **Same network at every size.** The 8-unit campaign was restarted with lists on 30 December 2026, with the user's
   approval. Otherwise size and network would change together.
2. **Pilots.** Two seeds per system at each size. They check the gain over the squad rules, the share of games that
   reach the limit, and how many generations are needed.
3. **Learning horizon.** With `gamma: 0.98`, a reward 100 ticks away counts for 13%. Crossing 57 cells by tank
   takes 114 ticks. The pilots should compare 0.98 with a value scaled to the map, about 0.986 at 16
   units, 0.99 at 32 and 0.993 at 64, the same for both systems.
4. **Opponents.** The frozen networks of the profiles were trained with 8 units and are weak in larger
   teams. Add pilot networks, as many from each system.
