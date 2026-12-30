# Contact pursuit policy evaluation

> **History.** This experiment ran on the former Python engine. Its code, profiles and commands
> are in [commit `bd62768`](https://github.com/HThomasH/GMCS/tree/bd62768).

This descriptive comparison uses revision 10 on Les Trois Passes, with the
approved 200 HP ship catalog, 360 half-second ticks, seeds 42–44 and both
seats. Each side starts with four tanks, two ships and two drones. The
opponent is the existing rule-based policy. The baseline is the revision 10
`ContactPolicy(True)`: legal shots first, pivot on an appropriate incoming
fire cue, otherwise random legal movement. The pursuit policy also uses only
the individual unit's report and legal action mask, and seeks a firing
position for a currently visible enemy or holds a useful firing angle during
cooldown. Random streams are indexed by seed, role, roster slot and decision
tick. Paired conditions use identical starting inputs and stream assignments;
their subsequent states and random choices can diverge when actions differ.

From PowerShell at the project root, run into a new output directory:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_contact_policy.py --output runs/contact-policy-new
```

The output includes the input files, hashes, source and runtime provenance,
per-match results, action traces and standalone replay HTML for both seats and
conditions at seed 42. The completed run is in `runs/contact-policy-evaluation/`;
open `replays/seed-42-team-0-pursuit.html` there to view the full game. Chrome
rendering was checked. Contact ticks refer to reports before a decision; shots
and hits refer to result ticks. A contact episode is a contiguous sequence of
decision ticks in which a particular observer currently sees a particular
enemy. Its conversion indicates whether that observer attacks or hits that
enemy during that episode. Different observers and renewed sightings form
separate episodes.

## Observed results

At seed 42, team 0, drone 7 first saw an enemy at decision tick 25, first
shot and hit at result tick 28, hit seven times and was destroyed at tick 40.
In the baseline it moved 114 times and never shot. Both games were wins, but
the team's normalized score fell from +0.270833 to +0.083333. On the archived
baseline observation at decision tick 31, a separate policy probe selected
north, reducing the distance to the sighted position from sqrt(13) to sqrt(8).
On the archived tank 3 observation at decision tick 48, baseline selected NE
and lost sight after result tick 49; pursuit selected IDLE. These are probes
on the same archived observations, not events in the new trajectory: tank 3
died at tick 28 in the pursuit game.

In that pursuit replay, unit 2 hits tank 11 at result tick 45 and idles on
the following decision while the target remains visible and in range, even
though eight moves are legal. The game lasts 144 ticks and records 15
destructions. All four seed-42 HTML replay action traces were replayed through
the engine and reproduced their states and scores.

Across six paired games, first visibility ticks were identical: 14, 8, 7, 11,
8 and 12. First shot ticks changed from 17, 12, 11, 13, 12, 17 to 17, 12,
10, 13, 12, 16. Baseline hit at least once in 127 of 703 contact episodes
(18.1%); pursuit did so in 89 of 211 (42.2%). The denominators differ sharply,
so this is not evidence that the same contacts converted more often. Total
shots rose from 158 to 222 and hits from 156 to 222. Damage dealt rose from
3,928 to 4,797, while damage taken rose from 3,355 to 4,590.

Mean normalized score fell from +0.024306 to +0.003472. The record changed
from three wins and three losses to three wins, one draw and two losses;
three paired scores improved and three worsened. These six games on one map
are descriptive, not a general estimate of effectiveness. All baseline
metrics matched the archived revision 10 run, and two action traces matched
byte for byte. The new policy changes behavior, but the mixed outcomes do not
establish a performance improvement.

## Replay with pursuit on both teams

The paired comparison kept the opponent's policy fixed so both conditions
could be measured against the same behavior. The symmetric replay uses
the pursuit policy on both teams with the same seed 42, map, deployment,
catalog, episode limit and random stream assignment as the paired run.
It is a separate demonstration.

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_contact_policy.py --both-pursuit 42 --output runs/contact-policy-both-42-new
```

The recorded match is in `runs/contact-policy-both-42/`. All 16 unit
observations can be selected in the replay. Team 0 wins at tick 360 with
13 surviving points to 10. The two units from the previous coastal duel
survive without encountering one another in this match. Tank 8 provides
a new example of the requested behavior. It moves to enter firing range
of tank 0 at tick 175 and hits it at tick 176. Applying pursuit to tank 10's
original decision at tick 117 separately produces a southward move that
makes ship 5 a legal target at tick 118.

## Ship health sensitivity and next work

An isolated 72-trial sensitivity check changed ship health only. At 200 versus
230 HP, surviving points in the coastal ship–tank setup changed from 0–6 to
4–0; the tank–drone passage remained 12–4; converging drones versus ships
changed from 6–0 to 4–0. Across the tested coastal combinations of lowest-ID,
nearest and lowest-health targeting, ships changed from three wins and six
losses to seven wins and two losses. This cross-target protocol is distinct
from the earlier reported 6–1–2 protocol. At 230 HP a ship survives five
45-damage tank hits and requires six to be destroyed. The 230 HP value is a
recommendation for review; the active catalog remains at 200 HP, and this
sensitivity check is separate from the policy comparison.

Future RL integration requires a distinct version covering revision 10,
the 360-tick scenario, eight masked pivot actions, and the receiving unit's
sector hint including its absence. Inputs, outputs and checkpoints must be
versioned, while the historical pilot remains reproducible. Retain team reward
and add individual contribution diagnostics; a visible-ally-position ablation
is a later experiment. Training and optimization remain paused until the user
explicitly requests resumption.
