# Revision 10 behavior evaluation

> **History.** This experiment ran on the former Python engine. Its code, profiles and commands
> are in [commit `bd62768`](https://github.com/HThomasH/GMCS/tree/bd62768).

The evaluation compares primary pivots and incoming fire cues on Les Trois
Passes using the [fixed scenario](https://github.com/HThomasH/GMCS/blob/bd62768/configs/fixed_rev10.yaml) and
[approved catalog](../configs/units_rev10.yaml). Each team starts with four
tanks, two ships and two drones. The time limit is 360 half-second ticks.
Both conditions use this map, catalog, deployment and time limit. The older
120-tick experiment keeps its original inputs. See the [game specification](game_specification.md#revision-10).

- Control uses revision 9. The baseline chooses uniformly among legal attacks
  when any are available, otherwise among legal moves. With neither, it idles.
- Treatment uses revision 10. The same policy prioritizes legal attacks.
  A tank or ship with an incoming fire cue and no legal attack pivots if the
  cue points outside its field of view. Otherwise it follows the baseline.
- Each condition faces the same built-in rule-based opponent in both seats
  for seeds 42, 43 and 44, for 12 matches in total. The engine seed is
  paired, and policy random streams are keyed by role, starting roster slot
  and decision tick. Actions can diverge after a cue changes a decision.

The comparison measures the combined revision and response policy. Unit
decisions receive their own reports and legal masks. The trusted runner
records first visibility, attack proposals, hits, pivots, cues and attacks
on the first decision after a pivot or immediately on receiving a cue.
First visibility uses the report tick. Attacks and hits use the engine's
result tick. Match results include normalized score, survival and damage.

From the project root with the package installed, run the evaluation into a
fresh output directory.

```sh
python scripts/evaluate_revision10.py --output runs/revision10-evaluation
```

The output contains the exact YAML inputs, source archive, runner and input
hashes, Git revision, runtime versions, trial plan and per-match results.
The first seed has standalone HTML replays for both conditions and seats
under `runs/revision10-evaluation/replays/`. Open a revision 10 HTML file
in a browser. Use **Full state** to see headings and pivots, or choose
**Unit … observation** in **View** to inspect that unit's own incoming fire
cue on its report tick. Seek to the preceding tick and step forward to see
when the marker appears and when the unit can next attack. The adjacent JSONL
records the submitted action batches, outcomes and decision cues.

## Paired results

| Measure | Revision 9 control | Revision 10 treatment |
| --- | ---: | ---: |
| Mean score | −0.041667 | +0.024306 |
| Wins / losses | 3 / 3 | 3 / 3 |

The mean paired score increased by 0.065972. Of the six pairs, three improved,
one tied and two worsened. Earliest enemy visibility matched in every pair.
In some pairs, the first attack came earlier in treatment. Treatment units
received 119 cues and pivoted 38 times. They proposed 13 attacks immediately
after a pivot, all of which hit. The result describes these paired episodes
with the specified opponent and response policy. The run is archived in
`runs/revision10-evaluation/summary.json`.

In the seed-42 revision 10 replay for team 0, select **Unit 3 observation**.
Frame 15 shows an incoming-fire cue from the north, frame 16 shows the pivot
and frame 17 shows the next tick's result. The match ended in a team 0 victory
after 114 ticks with score +0.270833 and four hits on the tick following a
pivot. The replay is `runs/revision10-evaluation/replays/seed-42-team-0-rev-10.html`.
All four saved action traces reproduce the outcomes and final display state
when replayed through the engine.

## Controlled matchups

The script was removed after use. To run the equal-point matchups again, check out
commit 876b118 and start from the project root.

```sh
python scripts/revision10_matchups.py --output runs/rev10-matchups
```

Each scenario ran with three seeds, both camps and both map orientations
for 12 trials. The initial units, headings, convergence goals and policies
are recorded in `runs/rev10-matchups/results.json`. All units prioritize
the lowest-ID legal shot. They otherwise idle, with the exception of
converging drones, which may take a legal move that gets closer to their
assigned goal. The matchup policies omit pivots.

| Hypothesized winner and matchup | Starting points | Wins | Final points in matchup order | End |
| --- | ---: | ---: | ---: | --- |
| Ships vs. tanks on the coast | 12 / 12 | 0 / 12 | 0 / 6 | Elimination at tick 46 |
| Tanks vs. drones in an open passage | 12 / 12 | 12 / 12 | 12 / 4 | Tick limit |
| Converging drones vs. ships | 8 / 8 | 12 / 12 | 6 / 0 | Elimination at tick 22 |

All permutations produced the indicated result for their scenario. The
coastal scenario contradicts its hypothesis under the archived deployment and
policies. These scenarios measure specific encounters on Les Trois Passes.

## Verification

```sh
python -m pytest
python -m ruff check .
```

Historical verification reproduced 12 archived action traces and two
archived 120-tick policy runs without optimization. In a separate seed-42
team-0 check, revision 10 with both policies ignoring cues reproduced the
revision 9 terminal state, metrics and action counts. Revision 10 still
recorded cues in telemetry. Verification passed 447 tests and seven
subtests, Ruff, source and wheel builds, and the headless README example.

This behavior evaluation
is a standalone simulation configuration. The separate first-contact
diagnostic and the observation comparison with and without visible ally
positions remain future experiments. Training is paused.
