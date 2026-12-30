# Centralized control against independent units

The project compares autonomous units with a team led by one AI. This is
centralized control: that AI receives everything its units know and chooses every action of every unit
at every tick. There is no third, hierarchical system.

The code, the profile names and the results still use the earlier name, `hive`. They will be renamed
once the current campaign is finished, because its networks are saved with that name.

## Two systems, one difference

Both systems are played by [the simulator](architecture.md#the-simulator), with configuration
version 9.

| | Centralized (`command: hive`) | Independent (`command: independent`) |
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

Fixed before the runs. `configs/hive_pilot.yaml` and `configs/hive_pilot_independent.yaml`, seeds 901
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

**Status:** approved by the user and launched on 30 December 2026. The rule below was fixed before any
run. No result yet.

**Question:** with the same training, is a team under centralized control stronger than independent units?

- **Training.** `configs/hive_campaign.yaml` and `configs/hive_campaign_independent.yaml` differ only
  in `command`. They are the pilot profiles with 2,400 generations instead of 240: 153,600 games per
  network. The final network counts. No earlier version is picked.
- **Networks.** Eight per system, seeds 1001 to 1008. Both systems share each seed, so each pair
  starts from the same weights and training scenarios.
- **Duels.** Each centralized network plays each independent network on 100 scenarios from both seats, 12,800 games.
- **Outside opponents.** Every network plays 100 scenarios from both seats against the squad, tactical
  and pursuit policies and networks 58 to 61, which take no part in this training. Network 60 is
  the current reference.

Fixture set 1 of evaluation seed 1000 is used, by `scripts/compare_hive.py`.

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
- The central commander receives its information instantly and without loss.

### Cost

Four runs at a time on this machine, 1.1 to 2.2 seconds per generation in the pilot: about four to
six hours for the sixteen runs. Keeping one checkpoint in 60 avoids storing about 40 GB.

The decision script was rehearsed on the four pilot networks with another fixture set (99). As expected
with two networks per system, it answers "undecided".
