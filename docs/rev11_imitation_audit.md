# Revision 11 imitation-only audit

> The imitation code, profiles and scripts were removed on 30 December 2026. Commit `5bdcb9d`
> is the last one that contains them. The results below stay valid.

## Setup and artifacts

The audit used the revision 11 goal-free profile on Les Trois Passes with
root seeds 42, 43 and 44. Each root collected six demonstration pairs
(12 games, balanced between the two fixed opponents and both seats) from
`ContactPursuitPolicy`. The four initially random rosters for each root
were fitted with three passes of masked action cross entropy, learning
rate 0.003 and batches of 256. Root and opponent streams were separate.

The four warm rosters per root are available in the separate
`post-imitation.pt` checkpoint. Slot 0 was selected before evaluation for
every root. It played eight games directly against the teacher, with
four fixed seed pairs interchanging the sides. The audit used validation
seed namespace 1 under `Stream.VALIDATION`, alongside a dedicated
demonstration stream. The phase used zero PPO optimizer steps, zero
evolution generations and zero test games.

The measured budget was 36 demonstration games (12,960 ticks and
82,384 records), 3,912 supervised optimizer steps across all twelve
rosters, and 24 evaluation games (8,640 ticks). Maximum parallel timings
on this machine were 110 seconds for demonstration collection, 13
seconds for fitting and 74 seconds for evaluation, excluding the gap
between phases and exporting the HTML. The collection, model updates
and inference ran on CPU.

Artifacts are in `runs/individual-rev11-imitation-audit`. Under
`seed-42`, the two `pair-1-student-side-*.html` files are standalone
replays of the predeclared first evaluation fixture. Each contains 361
frames, including deployment, observation overlays and the terminal
outcome. The trial seed was 12599184051990980732. The student drew from
seat 0 with four units destroyed and won from seat 1 with score +0.0625
and five destroyed. In the seat-1 replay, both sides took their first
shot at tick 67, student drone 14 was destroyed at tick 73, and the last
destruction was teacher tank 0 at tick 220. The student won on surviving
point value at tick 360.

The run directory also holds the teacher dataset manifests, configuration
copies, warm checkpoint fingerprints, source archives, evaluation rows
and `summary.json`. To reproduce, run the following from the repository
root using a fresh audit directory. Use the archived source and configuration
when reproducing the exact historical checkpoint.

```powershell
$auditOutput = "runs/individual-rev11-imitation-audit-repro"
foreach ($seed in 42, 43, 44) {
    python scripts/rev11_imitation_prepare.py $seed --output $auditOutput
    python scripts/rev11_imitation_evaluate.py $seed --output $auditOutput
}
python scripts/rev11_imitation_summarize.py --output $auditOutput
```

## Paired performance

| Initialization root | Mean student score | Wins / draws / losses | Mean seat 0 | Mean seat 1 |
| --- | ---: | ---: | ---: | ---: |
| 42 | −0.044 | 2 / 2 / 4 | −0.047 | −0.042 |
| 43 | −0.076 | 2 / 0 / 6 | −0.057 | −0.094 |
| 44 | −0.057 | 2 / 0 / 6 | −0.026 | −0.089 |
| All | −0.059 | 6 / 2 / 16 | −0.043 | −0.075 |

The three roots are the independent training replicates. The 24 games
measure the three paired evaluations. This study measures performance
of imitation-only rosters against the teacher. It has no paired random
initialization control for estimating the effect of imitation itself.

| Behavior | Student | Teacher |
| --- | ---: | ---: |
| Median first sighting tick | 39 | 40 |
| Games with an attack at the first legal opportunity | 17/24 | 24/24 |
| Attacks per legal-shot unit decision | 213/446 (47.8%) | 519/519 (100%) |
| Median first hit tick | 53.5 | 47 |
| Resolved moves that closed distance to a visible out-of-range enemy | 432/955 (45.2%) | 725/735 (98.6%) |
| Contact episodes with a successful hit | 156/604 (25.8%) | 186/424 (43.9%) |
| Pivot proposals | 248 (0.44% of decisions) | 8 (0.014%) |
| Pivots toward an incoming-fire cue | 0 | 8 |

Closing distance compares each resolved move with the nearest visible
enemy position at decision time. It is a proxy for pursuit and does not
credit lateral moves or detours. Legal-shot decisions use the start of
tick mask. A legal shot may fail when simultaneous movement changes the
attack snapshot. Sighting and legal-opportunity ticks are decision ticks.
Hit ticks identify the resulting event.

## Diagnosis before evolution

The student found the enemy in all 24 games and attacked at least once
in every game. The largest behavior gaps appeared after the first
sighting. On student observations with a legal shot, frozen execution
heads assigned 44.6% average probability to attacks. The highest
probability action was an attack on 66.1% of those decisions. On the
teacher's authorized observations with a legal shot, those figures were
55.0% and 78.8%. These calculations use the same recorded observations
with unchanged weights. They do not predict a greedy controller's match
score.

The demonstration archive contains 520 attack labels, one for each of
its legal-shot observations, out of 82,384 decisions. Only 22 decisions
are pivot labels. All 22 are tanks and none are ships. The student made
131 tank and 117 ship pivots, none while a cue was present. Drones never
pivoted in evaluation. The archive gives limited supervision to choosing
an attack over other actions and especially to cue-directed pivots.
Those are sample counts, not a causal explanation of the score gap.

Before spending a large evolution budget, compare the present student
with a supervised variant that samples more legal-shot and visible
out-of-range examples per minibatch. Keep the action legality, objective,
teacher and total demonstration budget fixed for that comparison. Report
shot use and closing-distance rates on a new paired validation suite
before considering a separate cue-targeted collection.

## Proposed evolution budget and protocol

Once the starting behavior is credible, start with evolution only
(`gradient_candidates: 0`). Use the same frozen warm population for a
later PPO ablation. The existing warm loader checks the entire
configuration, including the generation and gradient budgets. Prepare
an explicit transfer step before starting the next experiment. It must
validate compatible persistent model, map, unit, action and observation
settings, keep population order, compare all copied fingerprints with
the source checkpoint, and record its hash in both branches. Keep exact
source and budget checks within each branch's subsequent resumes.

The stabilized selection panel has four pairs per generation, balanced
between pursuit and random with attack priority. An incumbent and each
challenger play those same fixtures in both seats. A tied candidate
score retains the incumbent under the default elitism settings. Use a
separate fresh validation schedule and a sealed final-test schedule,
with separately reserved seed namespaces. Score against the fixed
pursuit teacher is the primary outcome. Report paired per-root validation
curves at initial, G5, G10, G20 and G30 checkpoints. Choose the
highest-scoring milestone on validation for each root and break exact
ties in favor of the earlier checkpoint. The first generation ranks
the initial rosters under the existing loop. Mutation starts at G2.
Make the sealed test an explicit evaluation of those selected checkpoints
after the horizon has been locked. The current loop emits a test report
at its configured final generation, so this needs separate scheduling
in the next protocol.

The following budget assumes the current simulation schedule of 32 fitness
games and eight validation games per generation, eight initial validation
games and sixteen final test games per root. CPU time is estimated at
13.5 seconds per game from the previous 480-game revision 10 pilot.
These are serial equivalents. Parallel throughput for long campaigns
needs a dedicated benchmark.

| Generations reported | Games across three roots | Maximum simulated ticks | Serial estimate |
| --- | ---: | ---: | ---: |
| 20 | 2,472 | 889,920 | 9.3 h |
| 30 | 3,672 | 1,321,920 | 13.8 h |

Generation 30 is the proposed first budget, conditional on verifying the
starting policy and authorizing the full run. An early flat curve is
descriptive. Reserve any 40–50 generation extension before viewing the
test. Apply the same decision to all roots and comparison branches.
For example, consider one extra block of ten generations if at least
two roots still improve from G20 to G30. That block costs another
1,200 games, up to 432,000 ticks and approximately 4.5 serial hours.
Technical defects such as invalid transitions or corrupt checkpoints
warrant stopping for investigation.

A matching 30-generation PPO branch with one gradient candidate per
generation adds 720 on-policy rollout games across the three roots, up to
259,200 ticks and about 2.7 additional serial simulation hours before
optimizer compute. Archive the actual games, ticks, elapsed time,
generations and optimizer steps separately. Keep the fixed evaluation
conditions and count demonstration data and supervised updates separately.
No evolution or PPO campaign was launched in this audit.
