# Centralized control against independent units

The project compares autonomous units with a team led by one AI. This is
centralized control: that AI receives everything its units know and chooses every action of every unit
at every tick. There is no third, hierarchical system.

Its first name was `hive`. Networks saved under that name still load.

## Two systems, one difference

Both systems are played by [the simulator](architecture.md#the-simulator), with configuration
version 9.

| | Centralized (`command: centralized`) | Independent (`command: independent`) |
| --- | --- | --- |
| Who decides | One commander for the team | One commander per unit |
| Known enemies | Seen by any unit of the team | Seen by the unit itself |
| Known allies | All, with their state | Those in sight |
| Orders of the same tick | Later units know the earlier ones | Unknown |

The network, menu of orders, starting behavior, reward, opponents, number of games and paired seeds
are the same. The network has one part per unit type (tank, ship, drone). Units decide in ID order.
Each entry holds the unit, then the known enemies and allies from nearest to farthest, seen from
that unit. An enemy sighting expires when a commanded unit sees its cell empty. A fallen unit stops
reporting, but its commander keeps its last sightings.

## Orders

At each tick a unit receives one order: follow the squad rules, hold, engage one known enemy, move
in one of eight directions or turn to one of eight headings. Engaging fires if the shot is legal,
otherwise turns toward an enemy in range, otherwise takes one step on the shortest path.

The game rules do not change. Example: a drone sees an enemy tank that a friendly tank does not see.
The commander can order the friendly tank to engage, and it drives toward the enemy. It cannot fire until
its own mask allows the shot. An independent tank does not have this enemy in its menu.

## Learning

At the start, the network follows the squad rules 95% of the time and tries another legal order
otherwise. PPO then changes these probabilities from the change in score of the whole team. No order
is rewarded for itself.

## Pilot

Fixed before the runs. `configs/pilot8_centralized.yaml` and `configs/pilot8_independent.yaml`, seeds 901
and 902, 240 generations of 32 games. Development evaluation on fixture set 1 of these seeds, with
200 fixtures from both seats against the squad, tactical and pursuit policies and against networks
45, 56 and 57. The pilot only checks that learning works, meaning a gain over the squad rules beyond
two standard errors. It does not compare the two systems: two seeds are too few.

### Results

Mean score over 200 fixtures from both seats, after 240 generations. The squad column is the scripted
squad policy playing the same fixtures. Standard errors are between 0.002 and 0.012.

| Opponent | Squad rules | Centralized 901 | Centralized 902 | Independent 901 | Independent 902 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Squad | 0.000 | +0.002 | −0.047 | −0.043 | −0.023 |
| Tactical | +0.167 | +0.038 | −0.069 | −0.058 | −0.015 |
| Pursuit | +0.33 | +0.197 | +0.240 | +0.272 | +0.253 |
| Network 45 | −0.05 | +0.044 | +0.017 | −0.026 | −0.028 |
| Network 56 | −0.32 | +0.098 | +0.030 | −0.052 | −0.027 |
| Network 57 | −0.30 | +0.085 | +0.009 | +0.002 | +0.018 |
| Mean | −0.03 | +0.077 | +0.030 | +0.016 | +0.030 |

Learning works: all four runs beat the squad rules on average, by 0.04 to 0.11, with large gains
against trained networks. All four also lost strength against the scripted policies during the first
120 generations. Three of them were still recovering at the end, so 240 generations is too short.
Centralized 901 was the only run at or above zero against all six opponents. With two seeds per system,
this does not show that centralized control is stronger.

## Campaign

**Status:** launched on 30 December 2026, stopped the same day after about 1,000 generations of the
first four runs, then restarted from zero at the user's request with games of 720 ticks (6 minutes) instead of 360. No network
of the stopped runs was evaluated. Restarted from zero a second time the same day, with the user's
approval, to use the [network with lists](scaling.md#a-network-for-any-number-of-units) that the larger sizes need. The three
runs in progress had reached generations 1,071 to 1,375. Only their training scores were read, to
compare the two networks. The rule below was fixed before any run and has not changed. The sixteen runs finished on
30 December without error. **Verdict: undecided**, see [Result](#result).

**Question:** with the same training, is a team under centralized control stronger than independent units?

- **Training.** `configs/campaign8_centralized.yaml` and `configs/campaign8_independent.yaml` differ only
  in `command`. They are the pilot profiles with 720 ticks instead of 360, 2,400 generations instead of 240 and the network
  with lists (`policy_schema: 3`): 153,600 games per network. The final network counts. No earlier version is picked.
- **Networks.** Eight per system, seeds 1001 to 1008. Both systems share each seed, so each pair
  starts from the same weights and training scenarios.
- **Duels.** Each centralized network plays each independent network on 100 scenarios from both seats, 12,800 games.
- **Outside opponents.** Every network plays 100 scenarios from both seats against the squad, tactical
  and pursuit policies and networks 58 to 61, which take no part in this training. Network 60 is
  the current reference.

Fixture set 1 of evaluation seed 1000 is used, by `scripts/compare_systems.py`.

### Decision rule

The sample is the networks, not the games: 100 games of the same network do not show what another
training would give. Intervals are 95% Student intervals over the eight networks.

| Verdict | Condition |
| --- | --- |
| Centralized control is stronger | The duel interval is above zero, the mean is positive from both seats, and centralized control is not clearly weaker against outside opponents (that interval is not entirely below zero) |
| Independent units are stronger | The same, reversed |
| Undecided | Anything else. The intervals are still reported |

Example: centralized networks win their duels by +0.08 on average, with an interval from +0.02 to +0.14, from both
seats, and score +0.01 more against outside opponents. The verdict is that centralized control is stronger. With
an interval from -0.02 to +0.18, it is undecided.

### Why eight networks

Four networks trained alike differ by about 0.04 to 0.05 in strength. In a simulation of this rule
with that spread, a true gap of 0.07 is found 63% to 80% of the time with eight networks per system,
against 16% to 24% with four. A gap of 0.10 is found at least 92% of the time. When there is no gap, a
wrong verdict for centralized control is found about 2% of the time. For scale, the squad policy beats the
tactical policy by 0.17. A gap below 0.05 would probably stay undecided.

### Limits

- Generations 600, 1,200 and 1,800 are also measured. If either system still gains more than 0.03
  between the last two measures, the result only holds for this training length.
- Everything is measured on one map, with these teams and this menu of orders.
- Games can still be cut by the clock. In 24 games between networks 56, 60 and 61, the winner differed from
  the winner at 3,000 ticks in 12% of the games at 360 ticks and in 4% at 720 ticks.
- The central commander receives its information instantly and without loss.

### Cost

Four runs at a time on this machine, about 1.2 seconds per generation: about three hours for the
sixteen runs. Keeping one checkpoint in 60 avoids storing about 40 GB.

The decision script was rehearsed on the four pilot networks with another fixture set (99). As expected
with two networks per system, it answers "undecided".

### Result

Measured once on 30 December 2026 with commit `6ccc500`, fixture set 1. **The verdict is undecided**: the
duel interval contains zero, by a small margin.

| Measure | Mean | 95% interval |
| --- | ---: | --- |
| Duels, centralized against independent | +0.043 | -0.006 to +0.092 |
| Score against outside opponents, centralized minus independent | +0.065 | +0.045 to +0.084 |

The duels favor centralized control equally from both seats (+0.042 and +0.044). It wins 58.7% of the 12,800 games,
draws 1.6% and loses 39.7%. This is a gap below 0.05, which the study was not sized to find.

Against outside opponents, each of the eight centralized networks (0.248 to 0.285) scores more than each of the
independent ones (0.184 to 0.223). This measure cannot give the verdict by itself: the rule only uses it as a safeguard.

| Opponent | Centralized: score, wins | Independent: score, wins |
| --- | ---: | ---: |
| All seven outside opponents | +0.264, 91.5% | +0.200, 86.1% |
| Squad rules | +0.272, 91.9% | +0.216, 91.7% |
| Network 60, former reference | +0.217, 87.4% | +0.129, 75.4% |

Mean score against outside opponents during training:

| Generation | 600 | 1,200 | 1,800 | 2,400 |
| --- | ---: | ---: | ---: | ---: |
| Centralized | 0.192 | 0.236 | 0.254 | 0.264 |
| Independent | 0.152 | 0.178 | 0.198 | 0.200 |

Both systems gain less than 0.03 between the last two measures, so the reservation about training length does
not apply. Win rates were counted afterwards, by playing the same games again. They describe the result and are not part of the rule.

Adding networks now, after seeing a result close to the limit, would make a false verdict more likely. It would need a new
rule, written before the new runs.

## Next step: 16 units a team

**Status:** after three pilots, the campaign finished on 1 January 2027. **Verdict: undecided, leaning toward centralized control**, see
[Result of the campaign](#result-of-the-campaign-at-16-units). The groups, maps, durations and network of the larger sizes are in
[From 8 to 64 units a team](scaling.md).

**Question:** does the gap between the two systems grow with the size of the teams? An independent
unit still knows its surroundings only, while the central commander knows what 16 units see. Learning is
harder for both systems, because twice as many units share one score.

The profiles are given in the [campaign plan](#campaign-plan). Those of the two systems differ only in `command`.
The first pilot used an earlier version of `configs/campaign16_*.yaml`, now replaced.

### Opponents trained with 8 units

A network with fixed places made for 8 units can play in a larger team. It reads the nearest 8 enemies and 7
allies and ignores the others. Example: a unit that knows 11 enemies gives its network the 8 nearest.

These networks are much weaker outside their own setting. The 45 × 45 map was the 8-unit island enlarged, since replaced. Mean score against the squad rules, 60
fixtures from both seats for the first and last columns and 30 for the others, fixture set 98 (standard errors 0.007 to 0.024):

| Network | 8 units, 32 × 32 | 8 units, 45 × 45 | 16 units, 32 × 32 | 16 units, 45 × 45 |
| --- | ---: | ---: | ---: | ---: |
| 45 | +0.04 | −0.10 | −0.25 | −0.20 |
| 53 | +0.11 | −0.10 | −0.13 | −0.16 |
| 56 | +0.32 | −0.04 | −0.15 | −0.12 |
| 58 | +0.14 | −0.18 | −0.23 | −0.24 |
| 59 | +0.27 | −0.07 | −0.16 | −0.20 |
| 60 | +0.19 | −0.09 | −0.12 | −0.18 |
| 61 | +0.30 | −0.17 | −0.19 | −0.20 |

The map alone or the number of units alone is enough to make all seven lose. They learned their exact
setting. They still beat the pursuit policy at 16 units. They remain varied opponents, but weak ones.

### Pilot result at 16 units

Four runs of 240 generations, finished without error on 30 December 2026. The gain over the squad rules had to be above two
standard errors for each network. **Only one network of four passes.** Scores over 100 scenarios from both seats:

| Opponent | Squad rules | Centralized 911 | Centralized 912 | Independent 911 | Independent 912 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Squad | −0.003 | +0.083 | −0.072 | −0.041 | −0.028 |
| Tactical | −0.026 | +0.057 | −0.077 | −0.073 | −0.064 |
| Pursuit | +0.339 | +0.333 | +0.335 | +0.312 | +0.265 |
| Network 45 | +0.212 | +0.225 | +0.174 | +0.158 | +0.118 |
| Network 56 | +0.244 | +0.172 | +0.196 | +0.196 | +0.178 |
| Network 57 | +0.235 | +0.211 | +0.163 | +0.186 | +0.188 |
| Mean | +0.167 | +0.180 | +0.120 | +0.123 | +0.110 |
| Gain over the squad rules | | **+0.013 ± 0.005** | −0.047 ± 0.004 | −0.044 ± 0.004 | −0.057 ± 0.005 |
| Games that reach the limit | 12% | 11% | 15% | 13% | 10% |

The gain during training, over 40 scenarios, and the same measure for the first four networks of each system in the 8-unit campaign, against
the same six opponents (standard errors 0.004 to 0.015):

| Generation | 0 | 60 | 120 | 180 | 240 | 480 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 units, centralized 911 | −0.028 | −0.054 | −0.064 | −0.058 | +0.013 | |
| 16 units, centralized 912 | −0.028 | −0.031 | −0.033 | −0.084 | −0.047 | |
| 16 units, independent 911 | −0.035 | −0.049 | −0.046 | −0.037 | −0.044 | |
| 16 units, independent 912 | −0.035 | −0.047 | −0.083 | −0.074 | −0.057 | |
| 8 units, centralized, mean of four | | −0.007 | +0.068 | | +0.142 | +0.237 |
| 8 units, independent, mean of four | | +0.075 | +0.134 | | +0.178 | +0.205 |

At 8 units, every network had passed at 240 generations. At 16, three networks are no better than at the start. The time limit is not
the cause: 10% to 15% of the games reach it. The pilot does not show the cause. Three explanations are possible:

- **Learning is only slower.** Twice as many units share one score. Centralized 911 improved in its last 60 generations.
- **The horizon is too short.** With `gamma: 0.98`, a reward 100 ticks away counts for 13%, on a map that takes 114 ticks to cross.
- **The opponents teach little.** The squad rules already beat the trained opponents, made for 8 units, by 0.21 to 0.24. At 8 units they lose to them.

### Second pilot at 16 units

**Approved by the user on 31 December 2026**, who asked to test the first two explanations and, to begin with, to train only
against the scripted policies that are the best on this map. These are the squad and tactical policies: they are about equal
(−0.026 for squad), and squad beats every other opponent measured by 0.21 to 0.34. Pursuit is scripted too, but much weaker, so it is left out.

Fixed before the runs:

- **Opponents.** Schedule `best_rules_v1`: of 32 scenarios per generation, 16 are against squad and 16 against tactical, each from
  both seats. No frozen network, no pursuit policy and no game against itself.
- **Runs.** Eight from the rules, 720 generations, seeds 911 and 912. `configs/pilot16_rules_*.yaml` keep `gamma: 0.98`.
  `configs/pilot16_horizon_*.yaml` change only `gamma`, to 0.986: a reward 100 ticks away counts for 24% instead of 13%.
- **Measure.** Same games as the first pilot. A network learns if its mean score against squad and tactical is above that
  of the squad rules, which is −0.015, by more than two standard errors. The four other opponents, never met in
  training, are reported to see whether progress carries over.
- **Is learning only slower?** The gain is measured at generations 120, 240, 480 and 720.
- **Does a longer horizon help?** The four pairs with the same system and seed are compared at generation 720. 0.986 is kept if it is better
  on average and in at least three pairs. Otherwise 0.98 stays, as at 8 units.
- **Do the opponents matter?** The runs with 0.98 differ from the first pilot only by their opponents, so generation 240 compares them.

Two seeds per system are too few to compare centralized control with independent units.

### Result of the second pilot at 16 units

Eight runs of 720 generations, finished without error on 31 December 2026. The table gives the gain over the squad rules against squad and tactical,
over 100 scenarios from both seats. Standard errors are 0.006 to 0.011. Bold means above two standard errors.

| Network | 120 | 240 | 480 | 720 | Wins at 720 | Gain on the four opponents never met, at 720 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent 911, 0.98 | −0.001 | **+0.036** | **+0.088** | **+0.149** | 83% | −0.025 |
| Independent 912, 0.98 | −0.013 | −0.015 | **+0.022** | **+0.113** | 70% | −0.158 |
| Centralized 911, 0.98 | −0.001 | −0.031 | −0.029 | −0.015 | 29% | −0.108 |
| Centralized 912, 0.98 | −0.012 | −0.076 | +0.014 | +0.004 | 39% | −0.038 |
| Independent 911, 0.986 | +0.008 | **+0.037** | **+0.034** | **+0.091** | 68% | −0.085 |
| Independent 912, 0.986 | −0.025 | −0.014 | +0.009 | **+0.039** | 50% | −0.128 |
| Centralized 911, 0.986 | −0.120 | −0.076 | +0.000 | **+0.052** | 57% | −0.104 |
| Centralized 912, 0.986 | −0.030 | −0.031 | −0.013 | **+0.104** | 81% | −0.150 |

The squad rules win 41% of the same games against squad and tactical, and 98% against the four others.

- **Learning is slower than at 8 units.** Two networks of eight pass at 240 generations, six at 720. Seven of the eight gained between 480 and 720,
  so they had not finished learning.
- **The horizon is undecided in fact, and 0.98 stays by the rule.** At 720, 0.986 is better by 0.009 on average but in only two pairs of four.
  It helps both centralized networks (+0.066 and +0.100) and harms both independent ones (−0.057 and −0.074). With 0.98,
  neither centralized network has learned. The order of the pairs changes between generations 480 and 720, and there are only two seeds, so this may be chance.
- **The opponents do not explain the first failure.** At generation 240 with 0.98, the gain against squad and tactical differs from the first
  pilot by −0.115 and −0.016 for centralized control, and by +0.079 and +0.016 for independent units: no common direction.
- **Training against two opponents narrows play.** All eight networks are worse than the squad rules against the four opponents they never met.
  They still win 71% to 96% of those games, against 98% for the rules.
- **Games get longer.** Against the four others, 12% to 67% reach the limit, against 8% for the rules. Against squad and tactical, 18% to 67%, against 20%.
  Against the four others, every network scores less in games that reach the limit than in games that end before. The cause has not been studied.

The standard errors cover the choice of scenarios, not the luck of a training run. Two seeds do not compare the two systems.

**The campaign should not start as planned:** with 0.98 the centralized networks may not learn, and the comparison would then measure
a training problem, not the value of centralized control.

### Third pilot at 16 units

**Approved by the user on 31 December 2026.** Fixed before the runs:

- **Runs.** The eight networks of the second pilot continue for 720 generations, to 1,440 in all, each with its own `gamma`. The scenarios are new: seeds 921
  and 922 replace 911 and 912. Profiles are `configs/pilot16_mixed_*.yaml`, started with `--start`.
- **Opponents.** Schedule `best_opponents_v1`: of 32 scenarios per generation, 8 are against squad, 8 against tactical and 4 against each of
  four frozen networks of the second pilot, from both seats. These are independent 911 and 912 with 0.98, and centralized 911 and 912 with 0.986, at generation 720.
  Each system gives its two best networks. Four of the eight runs thus also meet their own starting network.
- **Measure.** Same 100 scenarios from both seats as before, at generations 960, 1,200 and 1,440. The network at 720 is the reference.
- **Does each network learn?** Same check: at 1,440, its gain over the squad rules against squad and tactical is above two standard errors.
- **Which horizon?** A value of `gamma` can only be kept if its four networks pass that check. The second pilot showed that this
  condition was missing: a value that stops one system from learning would bias the comparison. If both values pass, 0.986 is kept if it
  is better on average and in at least three pairs of four, otherwise 0.98. If one passes, it is kept. If none does, there is no campaign.
- **Does play stop narrowing?** The four other opponents are still never met in training. The answer is yes if the gain against them rises
  from 720 to 1,440 on average and in at least six networks of eight.

The runs change both the opponents and the length, so an improvement cannot be credited to one of them alone. Two seeds do not compare the two systems.

### Result of the third pilot at 16 units

Finished without error on 31 December 2026. Gain over the squad rules, over 100 scenarios from both seats. Standard errors are 0.004 to 0.010.
Bold means above two standard errors. Networks keep the names of the second pilot.

| Network | Against squad and tactical: 720 | 960 | 1,200 | 1,440 | Wins at 1,440 | Never met: 720 | Never met: 1,440 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent 911, 0.98 | **+0.149** | **+0.093** | **+0.179** | **+0.161** | 82% | −0.025 | −0.046 |
| Independent 912, 0.98 | **+0.113** | **+0.093** | **+0.106** | **+0.163** | 80% | −0.158 | −0.118 |
| Centralized 911, 0.98 | −0.015 | −0.027 | −0.005 | −0.037 | 24% | −0.108 | −0.173 |
| Centralized 912, 0.98 | +0.004 | **+0.152** | **+0.271** | **+0.337** | 99% | −0.038 | −0.024 |
| Independent 911, 0.986 | **+0.091** | **+0.093** | **+0.130** | **+0.133** | 78% | −0.085 | −0.060 |
| Independent 912, 0.986 | **+0.039** | **+0.120** | **+0.130** | **+0.138** | 81% | −0.128 | −0.064 |
| Centralized 911, 0.986 | **+0.052** | **+0.038** | **+0.058** | **+0.098** | 70% | −0.104 | −0.079 |
| Centralized 912, 0.986 | **+0.104** | **+0.164** | **+0.189** | **+0.245** | 97% | −0.150 | −0.017 |

The squad rules win 41% of the same games against squad and tactical, and 98% against the four opponents never met.

- **Seven networks of eight learn.** Centralized 911 with 0.98 does not: after 1,440 generations it wins less than the rules and
  81% of its games reach the limit.
- **0.986 is kept by the rule fixed in advance**, because its four networks pass and one with 0.98 does not. The condition decides alone. Without it, 0.98 would
  stay: 0.986 is worse by 0.002 on average and better in one pair of four. The choice thus rests on one failed run, and avoids that risk rather than showing a gain.
- **Play stops narrowing, by the rule fixed in advance.** The gain against the opponents never met rises by 0.027 on average and in six networks of eight. All eight still
  do worse than the squad rules there, by 0.017 to 0.173, and win 67% to 96% of those games.
- **Networks of the same system differ a lot.** Centralized networks go from −0.037 to +0.337, independent ones from +0.133 to +0.163. The campaign may need more
  than eight networks per system to give a verdict. That cannot be known from two seeds.

These runs do not compare the two systems.

### Campaign plan

**Revised after the pilots, approved by the user on 31 December 2026.** Fixed before the first run. It replaces the first plan, which used `gamma: 0.98` and the opponents of the 8-unit campaign.

1. **Networks.** Eight per system, from the rules, seeds 1101 to 1108, `gamma: 0.986`, 2,400 generations. Both systems share each seed. The final
   network counts. No earlier version is picked and no run is replaced.
2. **Opponents.** The recipe of the pilots, the same for both systems. Generations 1 to 720 only meet squad and tactical. From 721 to 2,400, half of the games
   are against them, half against the four frozen networks of the third pilot's schedule, two per system. The first part uses `configs/campaign16_start_*.yaml`. The second uses
   `configs/campaign16_*.yaml` with `--start` and scenario seeds 1201 to 1208.
3. **Time.** The pilots took 5.5 seconds a generation on average, so about 15 hours on four cores, not 11. Generation files take about
   0.7 MB each, so only some of them can be kept.
4. **Verdict.** The decision rule above, unchanged, with fixture set 1, outside networks 58 to 61 and `configs/campaign16_centralized.yaml`. It is applied once, when all sixteen runs are done. A network that fails to learn
   still counts: leaving it out would favor the system that fails more often.
5. **Growth of the gap.** Let `d8` and `d16` be the mean duel scores of the centralized networks, and
   `h8` and `h16` the half-widths of their 95% intervals. The gap grows if `d16 - d8` is above
   `sqrt(h8² + h16²)`, shrinks if it is below the opposite value, and is undecided otherwise. Example: 0.05 ± 0.04
   then 0.13 ± 0.05 gives 0.08 against 0.064, so the gap grows.

Any change to this plan is written here before the campaign starts.

### Result of the campaign at 16 units

The sixteen runs finished without error on 1 January 2027, in 14 hours with stops. Measured once the same day with commit `679cde3`, fixture set 1. **The verdict is undecided**:
the duel interval contains zero, by a very small margin.

| Measure | 8 units | 16 units |
| --- | ---: | ---: |
| Duels, centralized against independent | +0.043 (−0.006 to +0.092) | +0.069 (−0.003 to +0.141) |
| Score against outside opponents, centralized minus independent | +0.065 (+0.045 to +0.084) | +0.062 (+0.024 to +0.100) |
| Duels won, drawn, lost by centralized control | 58.7%, 1.6%, 39.7% | 67.1%, 2.2%, 30.7% |
| Duels from each seat | +0.042 and +0.044 | +0.068 and +0.070 |

**Growth of the gap: undecided.** `d16 - d8` is +0.026, below the threshold of 0.087.

Seven centralized networks of eight have a positive mean in their duels, from −0.028 to +0.183. This spread is the reason for the wide interval.

| Opponent at 16 units | Centralized: score, wins | Independent: score, wins |
| --- | ---: | ---: |
| All seven outside opponents | +0.201, 88.2% | +0.139, 84.5% |
| Squad rules | +0.284, 95.7% | +0.194, 91.4% |
| Tactical rules | +0.260, 94.2% | +0.151, 83.0% |

Mean score against outside opponents during training:

| Generation | 600 | 1,200 | 1,800 | 2,400 |
| --- | ---: | ---: | ---: | ---: |
| Centralized | 0.147 | 0.142 | 0.169 | 0.201 |
| Independent | 0.148 | 0.111 | 0.133 | 0.139 |

Centralized control still gains 0.031 between the last two measures. By the limit fixed in advance, this result only holds for this training length.

Win rates and the two remarks below were computed afterwards. They describe the result and are not part of the rule.

- **Half of the duels (51%) reach the time limit.** Centralized control wins 77% of the duels that end before (+0.116) and 58% of those that do not (+0.025).
  Against outside opponents, 33% of its games reach the limit, against 67% for independent units. See [Why duels reach the limit](#why-duels-reach-the-limit).
- Taken together, weighted by their precision, the two sizes give +0.051, about three standard errors above zero. This was not planned, so it is a reason to test again, not a verdict.

As at 8 units, adding networks now would need a new rule, written before the new runs. With the spread measured here, a true gap of 0.07 would need about 13
new networks per system to be found 80% of the time, and 17 for 90%.

### Why duels reach the limit

Diagnosis of 1 January 2027, without training: one scenario from both seats for each of the 64 pairs, 128 duels per size, played on to four times the limit.

| | 8 units | 16 units |
| --- | ---: | ---: |
| Duels unfinished at the limit | 26% | 53% |
| Duels unfinished at four times the limit | 22% | 42% |
| Median time without a shot before the limit, unfinished duels | 578 of 720 ticks | 710 of 1,020 ticks |
| Mean duel score at the limit, then at four times the limit | +0.054, +0.054 | +0.094, +0.095 |

**Longer games would not help.** Fighting stops early and the leader changes in only 6% of the unfinished duels. At 16 units, during the quiet time of these duels, each side sees
an enemy about 60% of the time, but a unit could fire only 6% of the time. Survivors watch each other out of range. In 37% of them, one side only has ships
and the other has none, so they can hardly reach each other.

A likely reason, not tested: the score only counts surviving units, so nothing pushes a team to finish, and approaching risks a loss.

## Confirmation at 16 units

**Approved by the user on 1 January 2027**, who also decided to keep the game rules as they are, without an objective to hold. Fixed before the first run:

- **Question.** Is centralized control stronger than independent units at 16 units a team? The first campaign was undecided by a very small margin.
- **Networks.** Sixteen new ones per system, from the rules, seeds 1301 to 1316. Both systems share each seed. The networks of the first campaign take no part, because
  extending a test that nearly succeeded would make a false verdict more likely. The final network counts, no run is replaced, and a network that fails to learn still counts.
- **Training.** Exactly that of the [campaign](#campaign-plan), with the same frozen code (`679cde3`): `configs/campaign16_start_*.yaml` for 720 generations, then `configs/campaign16_*.yaml` for 1,680
  with scenario seeds 1401 to 1416.
- **Measure.** `scripts/compare_systems.py` once, when all 32 runs are done, with 100 scenarios from both seats, outside networks 58 to 61 and fixture set 2, whose scenarios have not been used
  at 16 units. This makes 51,200 duels.
- **Verdict.** The [decision rule](#decision-rule), unchanged, over sixteen networks per system. No result is read before the end, and no more networks are added, whatever the result.
- **Limits.** Generations 600, 1,200 and 1,800 are also measured. If a system still gains more than 0.03 between the last two measures, the result only holds for this training length.

In a simulation with the spread of the first campaign, a true gap of 0.07 is found 87% of the time, against 49% with eight networks. A gap of 0.05 is found 59% of the time, and 0.03 25%. With
no gap, each system wins by mistake about 2% of the time. Time: about 28 hours.

**Four machines.** On 1 January, after 7 finished networks and before any result was read, the user approved three more cloud machines to finish sooner. The first one trains seeds 1301 to 1306, the
second 1313 to 1316, the third 1310 to 1312 and the fourth 1307 to 1309.
Both networks of a seed are trained on the same machine, and the code, settings and verdict do not change. The launcher is on the temporary branch `claude/confirm16-share`. The networks
it exchanges are encrypted there, because the repository is public.

### Result of the confirmation at 16 units

The 32 runs finished without error on 2 January 2027. All used the same code and settings: only the seeds differ. Measured once the same day with commit `679cde3`, fixture set 2.
**The verdict is that centralized control is stronger**: the duel interval is above zero, the mean is positive from both seats, and centralized control is also stronger against outside opponents.

| Measure | First campaign, 8 networks per system | Confirmation, 16 networks per system |
| --- | ---: | ---: |
| Duels, centralized against independent | +0.069 (−0.003 to +0.141) | +0.109 (+0.075 to +0.143) |
| Score against outside opponents, centralized minus independent | +0.062 (+0.024 to +0.100) | +0.072 (+0.048 to +0.095) |
| Duels from each seat | +0.068 and +0.070 | +0.112 and +0.106 |
| Duels won, drawn, lost by centralized control | 67.1%, 2.2%, 30.7% | 75.6%, 2.0%, 22.4% |

All sixteen centralized networks have a positive mean in their duels, from +0.011 to +0.200. Fifteen of the sixteen independent networks lose on average. The best one, seed 1311, ties (−0.001).

| Opponent at 16 units | Centralized: score, wins | Independent: score, wins |
| --- | ---: | ---: |
| All seven outside opponents | +0.215, 90.8% | +0.143, 84.7% |
| Squad rules | +0.313, 98.0% | +0.194, 91.6% |
| Tactical rules | +0.279, 95.9% | +0.146, 82.1% |
| Network 60, former reference | +0.176, 87.5% | +0.140, 86.4% |

Mean score against outside opponents during training:

| Generation | 600 | 1,200 | 1,800 | 2,400 |
| --- | ---: | ---: | ---: | ---: |
| Centralized | 0.138 | 0.173 | 0.217 | 0.215 |
| Independent | 0.151 | 0.130 | 0.133 | 0.143 |

Neither system gains more than 0.03 between the last two measures (−0.002 and +0.010), so the reservation about training length does not apply here.

The remarks below were computed afterwards. They describe the result and are not part of the rule.

- **Where the advantage shows.** 54% of the duels reach the time limit. Centralized control wins 88% of the duels that end before (+0.181) and 65% of those that do not (+0.049).
- **Growth of the gap since 8 units: a sign, not a verdict.** The confirmation did not plan this measure. The [rule of the first campaign](#campaign-plan), applied to these sixteen networks alone, would say
  that the gap grows: +0.066, above the threshold of 0.060. With both campaigns at 16 units together, weighted by their precision, the gap is +0.100 at 16 units against +0.043 at 8, a difference of +0.057, about three standard errors.
  Map, composition, duration, learning horizon and training opponents change with the size, so the number of units cannot be credited alone. A third size would test it.
- **What the verdict covers.** These maps, teams, orders and training. Centralized control shares all information and also decides for every unit, so the verdict does not say which of the two gives the advantage.

## Pilot at 32 units

**Approved by the user on 2 January 2027**, after the confirmation at 16 units. Fixed before the runs:

- **Question.** Do both systems learn at this size, and in how many generations? Two seeds do not compare the two systems.
- **Runs.** Two networks per system, from the rules, seeds 931 and 932, 720 generations, with `configs/pilot32_*.yaml`. This is the first part of the recipe of the 16-unit campaign. What changes comes
  from [the design of this size](scaling.md#design): map, composition, groups, limit of 1,440 ticks, 16 scenarios per generation from both seats instead of 32, and `gamma: 0.99` instead of 0.986, scaled to the map.
- **Opponents.** Schedule `best_rules_v1`: 8 scenarios against squad and 8 against tactical. They were measured again on this map, 40 scenarios from both seats, fixture set 97. They remain the best
  scripted policies and are about equal: squad scores −0.026 against tactical, which scores +0.012 against squad (standard errors 0.007). Both win every game against pursuit, which is left out.
- **Measure.** 100 scenarios from both seats, fixture set 96, at generations 120, 240, 480 and 720.
- **Does each network learn?** Same check as at 16 units: at 720, its mean score against squad and tactical is above that of the squad rules in the same games by more than two standard errors.
- **Does progress carry over?** Also measured against four opponents never met in training: pursuit, network 60 and the two networks of seed 1311 of the confirmation, one per system, trained at 16 units. This is reported and decides nothing.
- **What next?** If all four networks learn, a campaign can be proposed to the user. If one does not, its training is studied or extended first. The share of games that reach the limit is reported.

Before the pilot, centralized network 1311 already beats the squad rules on this map without training there: the rules score −0.092 and win 11% of the games. Independent network 1311 loses to them, by 0.079. This is one network of
each system, the strongest of its kind in the confirmation. The pilot still starts from the rules, as the user wants for both systems.

Measured time per generation: 8.5 seconds for centralized control and 5.5 for independent units, the same for one network alone as for four at once. Two to three hours are expected, since games get longer during training.
