# Hive mind against independent units

The project compares autonomous units with a team led by one AI. That AI is a hive mind: it receives
everything its units know and chooses every action of every unit at every tick.

## Two systems, one difference

Both systems are played by [the simulator](architecture.md#the-simulator), with configuration
version 9.

| | Hive (`command: hive`) | Independent (`command: independent`) |
| --- | --- | --- |
| Who decides | One commander for the team | One commander per unit |
| Known enemies | Seen by any unit of the team | Seen by the unit itself |
| Known allies | All, with their state | Those in sight |
| Orders of the same tick | Later units know the earlier ones | Unknown |

The network, menu of orders, starting behavior, reward, opponents, number of games and paired seeds
are the same. The network has one part per unit type (tank, ship, drone). Units decide in ID order.
Each entry holds the unit, then the known enemies and allies from nearest to farthest, seen from
that unit. An enemy sighting expires when a commanded unit sees its cell empty. A fallen unit stops
reporting, but the hive keeps its last sightings.

## Orders

At each tick a unit receives one order: follow the squad rules, hold, engage one known enemy, move
in one of eight directions or turn to one of eight headings. Engaging fires if the shot is legal,
otherwise turns toward an enemy in range, otherwise takes one step on the shortest path.

The game rules do not change. Example: a drone sees an enemy tank that a friendly tank does not see.
The hive can order the friendly tank to engage, and it drives toward the enemy. It cannot fire until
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

| Opponent | Squad rules | Hive 901 | Hive 902 | Independent 901 | Independent 902 |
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
Hive 901 was the only run at or above zero against all six opponents. With two seeds per system,
this does not show that the hive is stronger.
