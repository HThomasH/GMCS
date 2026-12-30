# Gameplay specification

**Status: the simulator plays revision 11.** Revision 11 is revision 9 with the changes listed under
revisions 10 and 11. Earlier revisions, controller goals, replays of submitted actions and trusted
scripts that attack outside the action mask belong to the former Python engine, in
[commit `bd62768`](https://github.com/HThomasH/GMCS/tree/bd62768). Every action now follows the
mask. This document owns the semantics of the original
fictional grid game used in GMCS experiments. A gameplay decision becomes
authoritative here before a rule, generator or policy relies on it.

## Agreed scope

The simulator will use the same game dynamics for decentralized,
centralized and hierarchical decision makers. Each mode's information access
will be declared explicitly in the experiment protocol.

## Terrain

- Maps are square. Coordinates are zero-based `(row, column)` from the top left.
  Cells share an edge to be adjacent. The grid has no wrapping.
- Each cell contains exactly one of LAND, WATER or MOUNTAIN. Ground passage is
  possible on LAND and water passage on WATER. MOUNTAIN blocks both. Passage
  queries outside the grid raise an indexing error.
- Maps have 180-degree symmetry. On a map of size `n`, the cell at `(r, c)`
  matches the cell at `(n - 1 - r, n - 1 - c)`.
- All LAND cells belong to one connected component. All WATER cells belong to
  one connected component that touches each of the four edges, which gives
  access between opposite sides. Each MOUNTAIN component contains at least two
  edge-adjacent mountain cells and shares an edge with LAND. Mountain terrain
  may be omitted.
- There are two non-overlapping 2 × 2 squares of LAND related by rotation.
  A handcrafted map may supply the top-left corner of one square. The other
  follows from rotation. Without an explicit corner, the first valid pair
  in row-major order is used.
- Handcrafted maps use rows of `.` for land, `~` for water and `^` for mountain.
  They obey the same validity rules as procedural maps.

### Procedural maps

The default size is 64 × 64. Procedural maps accept integer sizes of at least 8,
an island fraction of total cells, and a mountain fraction of island cells.
The island fraction is strictly between 0 and 1. Mountain density is in
`[0, 1)`. The island includes both LAND and MOUNTAIN. WATER fills the rest.
The generator keeps a water border and places mountains inside the island.
Counts target the configured fractions, rounded to the nearest even count on an
even grid or odd count on an odd grid. A nonzero mountain target uses at least
four cells on even grids and three on odd grids. If the requested counts or
topology cannot be generated, the generator raises a map error.

Generation uses a dedicated NumPy PCG64 stream initialized with the supplied
unsigned 64-bit seed. Save the terrain settings, seed and GMCS revision for
replay. A paired experiment can use its shared scenario seed to reproduce
the same map in every decision mode.

### Worked example

```text
~~~~~~~~
~......~
~......~
~..^^..~
~..^^..~
~......~
~......~
~~~~~~~~
```

The grid has 32 LAND, 28 WATER and four MOUNTAIN cells. Starting anchors at
`(1, 1)` and `(5, 5)` both enclose four land cells. A ground passage query
at `(1, 1)` succeeds. A water passage query at `(0, 0)` succeeds.

## Units and teams

The unit types are tank, ship and drone. A scenario supplies one immutable
specification for each type. Health and damage use hit points. Attack frequency
uses attacks per second. Interaction and vision ranges use cells. Field of view
uses degrees, and movement speed uses cells per second. Maximum health and
attack frequency must be positive. The other numeric values are finite and
nonnegative. Field of view must be in `(0, 360]`, and point value is an integer.
The YAML example provides editable values for testing state initialization.

Each unit has a globally unique nonnegative integer ID and belongs to one of two
teams. Unit instances hold a type reference, a cell, a heading, current health,
attack and movement cooldowns in seconds, and lifecycle status. Heading is in
`[0, 360)`, with north at 0 and angles increasing clockwise. Active units have
positive health up to their type's maximum. Destroyed units have zero health,
retain their last position and release their cell. A cell can hold one active
unit. Tanks occupy LAND, ships occupy WATER and drones can occupy any terrain.

### Initial state

Both teams receive the same number of units of each type, with at least one unit
per team. On initialization, units are active with full health and zero cooldowns.
Team 0 faces north and team 1 faces south. Each position on team 1 is the 180-degree
rotation of its counterpart on team 0.

Automatic placement selects the closest valid cells to team 0's 2 × 2 land
anchor, measured by Manhattan distance to that region. A cell is assigned to the
closer starting region, with row-major tie breaking between rotated cells.
Placement processes tanks, then ships, then drones. A scenario can instead provide
every team 0 position explicitly along with its type. Coordinates must be in
bounds and passable for their type. Neither team's units may overlap, including
across the rotation. An infeasible layout fails before returning any state.

In the terrain example above, a tank at `(1, 1)`, ship at `(0, 1)` and drone
at `(3, 3)` can initialize team 0. Team 1 then starts at `(6, 6)`, `(7, 6)`
and `(4, 4)` respectively.

## Movement

A movement batch supplies at most one direction per unit ID. The eight compass
directions move one cell along the corresponding axes. Cardinal movement covers
one cell and diagonal movement covers `sqrt(2)` cells. An omitted unit waits.
A successful move updates the heading to the direction of travel.

The destination must be within the grid and passable for the unit type. For
diagonal moves the two flanking cardinal cells must also be passable for that
type. Flanking cells need no occupancy checks. Only active units can move or
block a destination. Occupancy is checked at the start and end of the batch.
Units may cross on different diagonals when their end cells differ.

### Simulation time

The configured time step is positive and measured in seconds. A unit with
zero movement speed is stationary. For other units, distance divided by
movement speed gives the delay between the start of this move and readiness
to start another. A proposal is eligible when its movement cooldown expires
within the current time step. A cooldown expiring at the step's end makes the
unit ready for the next step. Successful moves add their delay to the remaining
cooldown, and the step's duration is deducted with a floor of zero. Units that
wait or fail only reduce their cooldown. The resolver samples one proposal per
unit per step, so a coarse time step limits movement to one cell per step.

### Simultaneous resolution

First validate each proposal against the same starting state. A chain into
an empty cell can move. Resolve it from the vacancy backwards. When multiple
eligible units can fill that vacancy, draw uniformly with the caller-owned RNG.
Process starting vacancies in row-major order and contenders in unit ID order.
The winning unit opens its starting cell to the next link in the chain.

Units in a closed cycle can all move together, including a two-unit exchange.
A proposal from outside the cycle cannot displace a cycle member. A chain
ending at a unit that waits, fails validation or loses a contest stays blocked.
Only genuine contests for a reachable vacancy consume a random draw.

For example, tanks at `(1, 1)` and `(1, 2)` both proposing east can move to
`(1, 2)` and `(1, 3)` when the last cell is empty. If the second tank proposes
west, the two tanks exchange positions. If it waits, both stay in place.

## Perception and interactions

Visibility is evaluated from the observing unit's position and heading. The
distance between cell centers is Euclidean. A cell is visible at or within the
unit's vision range and within half its field of view on either side of the
heading, including the cone edges. A field of view of 360 degrees covers every
direction. An active unit can see its own cell, including at zero vision range.

Line of sight traces the closed segment between cell centers. LAND and WATER
are transparent. For a tank or ship observer, an intermediate MOUNTAIN cell
blocks sight, including either flanking cell when the ray passes exactly
through a grid corner. A mountain at the destination can itself be seen.
Drone observers ignore mountain occlusion and still use their configured range
and field of view. Units themselves do not block sight. Visibility of the
terrain is distinct from detecting an active unit on that terrain.

A legal attack target is a visible active enemy within the attacker's
interaction range, including the range boundary. The attacker must be active
and its attack cooldown must expire before the end of the current time step.
An accepted attack delivers the attacker's fixed damage and schedules the next
attack using the reciprocal of attack frequency in seconds. Cooldowns use the
same time convention as movement. Waiting and rejected attacks advance the
attack cooldown by elapsed time without adding a delay.

The interaction batch maps attacker IDs to requested target IDs. All attacks
use the positions, headings, health, team membership and cooldowns at the
start of that batch. Damage from all accepted attacks is applied together.
A unit that is destroyed in the batch can still land its accepted attack.
Health is floored at zero and a unit that reaches zero becomes destroyed.
Fractional health and damage use the decimal values represented by their
configured numbers when summing damage and subtracting it from current health.
The result is stored as ordinary numeric health for the next tick.
Targets are supplied by callers. Eligibility and damage use no random draws.

For example, on the terrain above, a tank at `(3, 2)` looking east can see the
mountain at `(3, 3)`. The mountain blocks the tank's view of a unit at
`(3, 5)`. A drone at `(3, 2)` with sufficient vision range and the same heading
can see the unit at `(3, 5)`. If two eligible enemies have 20 HP and each deals
20 damage, their simultaneous attacks destroy both. Ten accepted hits of 0.1
damage reduce a unit starting with 1.0 HP to zero.

## Episode lifecycle

A headless episode starts at tick zero with a validated initial state, a
positive finite step duration in seconds, a positive integer step limit with a
finite maximum elapsed time and an unsigned 64-bit engine seed. The initial
state can come from either a handcrafted
or a procedural scenario. Reset restores the initial state, clears the tick log
and reinitializes the engine's dedicated NumPy PCG64 stream with that seed.
Only movement contests draw from this stream. Replaying the same initial state,
settings and action batches under the same software versions yields the same
states and tick events, regardless of action mapping order.

Each tick accepts a mapping from unit ID to one action. `MOVE` specifies one
compass direction, `ATTACK` specifies one target unit ID, and `IDLE` has no
payload. An omitted active unit idles. A malformed batch or an unknown acting
unit ID is an input error and leaves the episode unchanged. A well-formed
action that fails a gameplay check, such as a blocked move or an attack on an
unknown target, reports its rejection and still consumes the tick. An explicit
action by a destroyed unit reports its inactive status.

Resolve movement first with the complete starting occupancy, then resolve
attacks from the resulting positions and headings. Both phases run every tick
and each advances its own cooldown clock once. Damage and destruction follow
the simultaneous attack rules. At the end of the tick, record the tick number,
elapsed time (tick number times step duration), action and outcome for each
acting or idling unit, IDs newly destroyed, and the episode outcome if terminal.
Destroyed units already absent from the action batch have no idle entry.

The episode ends when either team has no active units or the configured step
limit is reached. If both teams have no active units, the end reason is `DRAW`.
If exactly one team has no active units, the end reason is `ELIMINATION`.
Both checks take precedence over `TIME_LIMIT`. An initial state meeting either
elimination condition is terminal at tick zero. Terminal episodes accept no
further ticks, policy callbacks or instruction updates until reset. Policy
dispatch rejects the request before invoking the callback or consuming policy
randomness. The host can still inspect reports. Winning teams are determined
by the scoring rules below.

For example, in a trusted action script with 1-second steps, an attack with a range of one cell is rejected
as out of range when the target is two cells away and remains there.
If the target instead moves one cell toward the attacker on the same tick, the
attack can hit using its new position. If the hit destroys the last enemy on
the episode's last allowed tick, the result is an elimination win. If both
teams' last units instead land lethal attacks on one another, the result is a
draw. Revision 5 defines episode replay; earlier revisions defined only
individual rules and trial planning.

## Decision information

At decision tick zero, capture reports from the reset state. For every later
decision tick, capture reports from the state after the preceding engine step,
before receiving any policy choice for this tick. Generate one report per unit
from that same state. The report contains the complete static terrain grid
and starting anchors, the unit's own state, full type specification and
deployment cell, and its current goal if assigned by a controller. Terrain codes use LAND
`0`, WATER `1` and MOUNTAIN `2`, in row-major order. A separate row-major
visibility mask uses `1` for currently visible cells and `0` for unknown occupancy.
A visible cell without a current contact or the observer itself is empty.

An observer detects other active units of either team in currently visible cells.
Every contact contains only the observed unit ID, team ID, type, cell, heading
and health. A direct sighting replaces that observer's previous reading and
records the current decision tick. A contact last seen in an earlier tick retains
its previous values and timestamp, marked as historical. Seeing a previously
occupied cell empty shows current vacancy. It leaves the last sighting intact.
Hidden movement, health changes and destruction do not update a contact.
An observer receives no entries for units it has never detected. At reset it
receives the initial opponent counts by type, including zero counts. These
counts stay fixed throughout the episode. Reset clears all contact histories.
A destroyed unit's report is available to the simulation host for inspection.
Its visibility mask is all zero and its contacts, if any, are historical.
Only active units participate in policy decisions.

In decentralized mode each unit policy receives its own report. A controller
receives its identity, its own parameters and the separate raw reports of its
direct subordinates, including their current assignments. Each unit can have
one direct controller from the same team. The destination assignment interface
accepts a goal and named parameters for each active subordinate. Goal coordinates
must be inside the grid. Parameter names are unique nonempty
strings and values are booleans, integers, finite floats or strings.
An assignment replaces the unit's goal and parameters immediately for its
decision that tick and persists until replaced or reset. Each unit policy sees
only its report and its own assignment. Communication is vertical between the
controller and its direct units. There are no peer exchanges or direct
messages from opponents. Reports and assignments are immutable values.

For example, on the terrain above, a tank at `(2, 5)` looking south with vision
range one detects an enemy drone at `(3, 5)` with 20 HP at tick zero. The drone
moves south to `(4, 5)` before tick one, beyond the tank's range. The mask
shows `(3, 5)` visible and empty, and the drone contact still
shows `(3, 5)` and 20 HP from tick zero, marked historical. A later sighting
replaces that record. If the tank's controller assigns a goal at tick one,
the tank receives it for its tick-one action. Its allies' reports stay at the
controller. Revision 6 specifies which information can reach policy decisions.
The engine action replay defined in revision 5 is unchanged.

## Modular decisions

The common goal is `HOLD` or `GOTO(x, y)`, with x as column and y as row.
`HOLD` suppresses move proposals while allowing attack or idle. A `GOTO` goal
must be on the grid. Reaching the destination also suppresses movement for
that decision. A destination is an intent, so it need not have a known path.

Autonomous units select their goal from their own reports each decision tick.
In destination-based hierarchical control, a controller assigns goals to its
direct active subordinates using their authorized reports. An assigned goal
persists until replaced or reset. A subordinate without an assignment holds.
Both modes use the same type-specific movement, target and action interfaces.
In direct centralized control, a controller chooses primary actions for its
direct active subordinates.

The action mask uses the tick-start state and the unit's own observations.
It lists move eligibility in compass order N, NE, E, SE, S, SW, W, NW.
Terrain, diagonal clearance and movement readiness determine move eligibility.
Joint occupancy and contention are resolved by the engine. Attack mask entries
are indexed by the sorted IDs of currently observed contacts and admit only
eligible enemy targets at their current cells. Historical contacts have no
entries. An active unit in a running episode can always idle. A destroyed unit
has no legal actions. Direct unit actions and controller actions are validated
against this same mask for the unit that would execute the action. The modular
interface also applies the goal's movement restriction to its proposals. A
controller can use its reports to coordinate goals and movement, but a peer
sighting or information passed in a goal or parameter grants no attack
eligibility. Trusted script and replay submissions use the engine interface,
which validates and resolves attacks after movement.

For example, a unit at (row 2, column 3) with `GOTO(4, 2)` can propose east
if terrain and cooldown allow it. That proposal can succeed even if a unit
currently occupies the destination, provided the occupant moves away in the
same batch. With `HOLD`, east is masked and a visible enemy in range can still
be targeted.

For example, a tank at (row 2, column 2) with vision and interaction range one
cannot target an enemy at (row 2, column 4) at tick start, even if its controller
sees that enemy in a second tank's report. An attack from a unit policy or
controller is rejected for the first tank, even if the enemy moves west on
the same tick. The second tank may attack if its own mask permits that target.
A trusted script can submit the first tank's attack and the enemy's westward
move together, and the engine can register a hit from their resulting cells.
Revision 9 applies the policy eligibility contract across dispatch interfaces.

### Reference ship patrol

When a ship under the direct destination controller reaches its assigned
`GOTO`, the controller uses the ship's terrain and current contacts to assign
another reachable water cell. It prefers water adjacent to land or mountains
and visits waypoints in angular order around the map center. Ships deployed
toward opposite starting regions sweep in opposite directions. The controller
excludes current contacts and other reserved destinations from waypoint choices.
It keeps an unfinished `GOTO` or explicit `HOLD`. If no waypoint is available,
it keeps the reached `GOTO` and checks again on the next assignment. The
rule-based unit policy continues to prioritize attacks and firing position.

For example, on a three-cell horizontal strip of water between two rows of
land, a ship at the west end with a reached `GOTO` can patrol to the middle
or east end. If a current contact occupies the middle cell, the east end is
also unreachable. The controller keeps the west goal until a path opens.

## Outcome, scores and training rewards

A team's surviving value is the sum of the configured point values of its
active units. A unit contributes its full point value while active, regardless
of remaining health. A destroyed unit contributes zero. At termination the team
with the higher surviving value wins. Equal surviving values always yield a draw
with no winning team. This includes mutual elimination, a tie at the limit and
elimination where the remaining team's units all have zero point value. The
outcome records the end reason and whether there is a winner separately.

Let `V_initial` be the combined value of both teams' active units at tick zero.
This denominator stays fixed until reset. For teams `A` and `B`, the score on
any snapshot is `S_A = (V_A - V_B) / V_initial` and `S_B = -S_A`. If
`V_initial` is zero, both scores are defined as zero throughout that episode.
Terminal comparisons use the integer point totals.

The default reward for each team on a successful step is the successor score
minus its previous score. The undiscounted sum over an episode equals the
terminal score minus the tick-zero score, up to floating-point rounding. A
tick-zero terminal episode has no step rewards. The engine publishes outcomes.
A runner computes rewards and records evaluation metrics from the episode
outputs. A future learner owns its optimization loss.

For example, if the teams start with values 8 and 12, their scores start at
-0.2 and 0.2. If team B loses a unit worth 6 and both teams reach the time
limit, the terminal values are 8 and 6. Team A wins, its final score is 0.1,
and its cumulative reward is 0.3. Team B receives -0.3. Revision 7 preserves
tick transitions and changes winner reporting for time-limit finishes and
zero-point elimination. Studies that use termination outcomes must apply the
same revision to all trials.

## Revision 10

The integer game rules revision selects the rules for the entire episode.
Revision 9 remains the default. The following additions apply to revision 10.
Record the revision with the episode inputs and replays so that revision 9
experiments can still run with their original rules and unit catalog.

### Pivot in place

`PIVOT(direction)` is a primary action with exactly one of the eight compass
directions as payload. It uses the same headings as movement, starting north
at 0 degrees and increasing clockwise in 45-degree increments. An active unit
in a running episode may pivot to any of these headings, including the one it
already faces. Its legal-action mask offers pivots independently of movement
readiness, attack readiness and goal restrictions. Destroyed units have no
legal pivots.

Resolve movement, apply pivots and then evaluate the joint attack batch.
The pivot changes only the unit's heading and uses its primary action for
the whole tick. The unit stays in its cell, and both cooldowns advance as
on an idle tick. A pivoting unit can be targeted in the same attack batch.
The unit may attack from its new heading on the following tick if it survives
and satisfies ordinary visibility, range and attack cooldown checks. Heading
never changes the damage dealt by a successful attack.

For example, a north-facing tank with an enemy due east can select
`PIVOT(E)`. It stays at its original cell, ends the tick facing 90 degrees,
and does no damage that tick. If it survives and the enemy is visible,
in range and the tank is ready, its next decision can attack the enemy.

### Incoming fire direction

If a unit survives a tick in which at least one successful individual hit
caused positive damage, its own next decision report carries the compass
sector of the highest-damage individual hit. Use the attacker's position
relative to the target in the attack snapshot, after movement and before any
damage is applied. Use the nearest of the eight compass headings. Ties at
sector boundaries go to the clockwise sector. Equal damage from different
sectors chooses the first in compass order N, NE, E, SE, S, SW, W, NW.
If positions coincide, the hit has no direction and ranks after hits with a
direction at equal damage. A strongest hit without a direction yields an
absent hint. Use individual damage, before combining attacks or clamping
remaining health. Simultaneous shots from attackers destroyed in the same
batch participate under the usual attack rules.

The hint contains only that sector and is absent on reset, for destroyed
units and for reports without an eligible hit in the preceding tick. Its
lifetime is one decision tick. A new hint requires a new hit. The target's
own report is the only unit report that carries it. Ordinary visibility,
contact memory, attack eligibility and communication access still apply.
The hint does not reveal the attacker's identity, distance, exact cell or
health. In particular it never creates a contact or permits a blind attack.

For example, a surviving tank takes hits of 20 from NE and two hits of 12
from S. Its next report contains NE, even though the hits from S add up to
more damage. If the tank instead suffers equal highest hits from N and E,
its next report contains N in either proposal order. The following report
omits the hint if the tank takes no positive damage on the intervening tick.

### Les Trois Passes experiment

The separately configured revision 10 experiment uses the fixed Les Trois
Passes map and 360 ticks of 0.5 seconds, for a 180-second maximum. The episode
ends on team elimination or the tick limit, and the winner is decided by
surviving point value. Both teams deploy four tanks, two ships and two
drones. Point values, vision, field of view and movement speed use the
revision 9 fixed-map catalog values.

| Unit | Health | Damage per hit | Attack interval (s) | Interaction range (cells) | Point value |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tank | 90 | 45 | 4.5 | 3 | 3 |
| Ship | 200 | 20 | 3 | 4 | 4 |
| Drone | 45 | 12 | 1 | 3 | 2 |

Store attack frequency in the catalog as the reciprocal of the interval
in seconds. The 120-tick historical fixed-map experiment keeps its original
duration, catalog and revision.

Equal-point comparisons on Les Trois Passes test three terrain-dependent
hypotheses. Ships should prevail over tanks on the coast, tanks should
prevail over drones in open passages, and converging drones should prevail
over ships. Use the same point budget on both sides of each comparison,
swap sides and record the deployment, policy and seed. Report the resulting
surviving value and match outcome. These are hypotheses about controlled
scenarios, so outcomes remain determined by the simulation rules above.

## Revision 11

Revision 11 inherits revision 10 and restricts `PIVOT` to active tanks and
ships. A drone has no legal pivot direction, including its current heading.
The engine rejects a submitted drone pivot before resolving any action in
that batch. The tick, unit states, observation reports and random stream
stay at their pre-submission values. The controller may resubmit a valid
batch for the same tick.

Drone headings still follow successful movement, and the drone keeps its
360-degree field of view, attack eligibility and incoming fire indication.
The action schema keeps all eight pivot slots so the same interface can
serve all types. A revision 11 drone's mask sets all of those slots to false.
Revision 10 continues to allow drone pivots for historical experiments.

For example, a north-facing drone at row 3, column 3 cannot select
`PIVOT(E)`. If a batch contains that action along with a tank's valid
attack, the engine rejects the batch and both units stay at tick zero. If
the drone then submits a legal `MOVE(E)`, it ends tick one at row 3,
column 4, facing east. In a separate valid batch a tank or ship can still
use `PIVOT(E)` to face east without leaving its cell.

The revision 11 Les Trois Passes profile uses the revision 10 catalog,
composition, map and time limit. Its replay metadata records revision 11
and uses the existing display format. Results from revision 10 and 11
must record the rules separately because their drone action sets differ.

## Decisions awaiting specification

| Area | Question an implementation needs answered |
| --- | --- |
| Pairing | Which random events beyond the initial scenario should be matched across trials? |

## Accepting a rule

Document the relevant state and inputs, units and valid ranges, the exact
transition or observation, and the behavior at boundaries. Give at least one
worked example with an expected result that a deterministic test can check.
For changes affecting existing experiments, record the specification revision
and whether earlier results can still be compared.
