# Revision 10 pilot behavior audit

> **History.** This experiment ran on the former Python engine. Its code, profiles and commands
> are in [commit `bd62768`](https://github.com/HThomasH/GMCS/tree/bd62768).

## Reproducible replay

The strongest of the nine generation champions on the fixed validation
suites was seed 42, generation 2, policy `ppo-2-1`, with mean score
−0.096354 across eight matches. Its first archived fixture against
`fixed/pursuit` was reproduced in both seats on Les Trois Passes using
trial seed 12060120700833472423. Both terminal scores and all archived
contact metrics matched exactly. Each standalone HTML contains all 361
frames, the unit observation overlays and the outcome at the time limit.

| Model seat | Score | Model survivors | Opponent survivors | First sighting | First hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | −0.166667 | 4 | 7 | 39 | 51 |
| 1 | −0.020833 | 7 | 7 | 133 | 147 |

Artifacts are in `runs/erl-rev10-pilot/behavior-audit`. The two HTML files
can be opened directly. The per-action traces label actions by their
resolution frame. First-sighting ticks record the preceding observation.
To regenerate these two files and the diagnostics, run the following command
from the repository root. It runs the archived pilot package and verifies
the input and checkpoint fingerprints before playing.

```sh
python runs/erl-rev10-pilot/behavior-audit/reproduce.py
```

## Why the model turns

The execution head samples from a single masked categorical distribution.
Eight distinct outputs represent pivot directions. Revision 10 makes all
eight legal for any active unit, including drones and the current
orientation. With no available move or shot, the eight pivots compete
with one idle output. A `HOLD` goal can also remove legal moves while
leaving all pivots available.

Across the two replays, the model pivoted on 2,821 of 4,838 decisions
(58.3%). Its mean pivot probability was 58.6%. Giving the same legal
actions equal logits on each recorded observation yields 58.3%. This
comparison holds the visited observations fixed. It does not simulate
the behavior of an alternative policy in a fresh match.

- There were 2,814 pivots with no incoming-fire cue, 351 pivots to the
  current heading and 520 drone pivots. These counts can overlap. Drone
  visibility and firing eligibility are independent of their heading.
- Where idle and the eight pivots were the only legal choices, the model
  pivoted on 827 of 928 decisions. With at least one move available in the
  effective execution mask, it still pivoted on 1,992 of 3,904 decisions.
- In seat 0, tank 0 pivoted from frames 313 through 327 while staying
  at (28, 17) in row-column coordinates. It could move at every decision
  and saw no enemy and received no cue during the sequence.
- In seat 0, drone 7 could shoot drone 14 on every action from tick 45
  through tick 51. It moved three times and pivoted four times. Both
  drones were destroyed at tick 51. Tank 1 fired the model's only shot
  in that match and destroyed drone 14. The simultaneous drone losses
  left the score at zero on that tick.
- Across the pair, the model took two shots in 27 unit decisions with
  a legal target and chose to pivot 13 times on those decisions. These
  two matches isolate examples, with limited precision for a population
  rate.

## Why validation declined

Each row includes the same fixed validation fixtures for each of the
three initialization seeds, four games per opponent per seed. The
champion used in those games was selected on a separate, smaller fitness
panel that changed across generations. Current and historical opponents
were part of that selection panel.

| Generation | Mean score | Pursuit | Random with attack priority | Pivot share |
| --- | ---: | ---: | ---: | ---: |
| 1 | −0.153 | −0.181 | −0.125 | 58.7% |
| 2 | −0.180 | −0.252 | −0.108 | 58.6% |
| 3 | −0.202 | −0.288 | −0.116 | 58.4% |

The drop is concentrated against pursuit. Median first contact moved
from tick 49.5 to 50.5. Among games with a hit, median first hit moved
from tick 106 to 136, and total attacks fell from 53 to 48. Contact
episodes that produced a hit were 47/1,128 and 44/1,070 respectively.
The near-constant pivot rates cannot explain the change by themselves.

For seed 42 at generation 3, selection preferred a mutation scoring
−0.018 over the retained generation-2 model scoring −0.057 on that
generation's common fitness fixtures. The mutation scored −0.164 on
fixed validation, where the retained model had scored −0.096. The
largest seed-level decline was seed 43 at generation 2, when another
mutation became champion and validation went from −0.190 to −0.318.
That same policy was retained in generation 3. Seed 44 improved by
0.008 from generation 1 to 3. The pilot cannot estimate the separate
effects of evolution and PPO from these champion scores.

The approved team reward changes only with surviving point differences.
Only 201 of 25,864 PPO collection ticks had a nonzero immediate reward.
With gamma 1, a later loss still produces a return for previous
decisions. A team return can therefore credit or fault many decisions
before the event and across all units. The pilot cannot tell whether an
individual pivot or a missed shot caused that return.

## Proposed checks before another pilot

1. Evaluate an optional execution-only pivot mask on the same fixtures.
   Keep pivots for tanks and ships facing away from a reported damaging
   shot, directed toward its indicated sector. Allow the game to continue
   accepting the existing legal actions. Keep a versioned unchanged
   control, and test the effect on first hit and final score because
   useful search pivots without a cue will also be excluded.
2. Use pursuit demonstrations to teach legal firing, approaching visible
   targets out of range and maintaining contact while reloading. The
   approved imitation comparison measures the model immediately after
   imitation and after PPO against the rule teacher and a matched
   random-initialization PPO control. Preserve the existing team reward.
3. Use a fixed common fitness reference panel to confirm that a candidate
   outperforms its incumbent before replacing it. Keep current and historical
   opponents for rollout diversity. Calculate terminal score as the primary
   outcome and report legal firing opportunities and conversion alongside
   first sighting and first hit. Reserve separately seeded test matches
   for the final comparison.

### Inference-only pivot mask check

The cue-directed variant was tested with the same weights and same eight
validation matches of the seed-42 checkpoint. The audit removed pivot
outputs from the sampled execution distribution except for a tank or ship
receiving a cue outside its current field of view. In that case the
indicated sector was the only available pivot. This was applied in the
audit process and left the game and learning implementation untouched.

| Metric | Original | Cue-directed |
| --- | ---: | ---: |
| Mean terminal score | −0.096 | −0.044 |
| Mean against pursuit | −0.130 | −0.031 |
| Mean against random with attack priority | −0.063 | −0.057 |
| Pivot proposals | 11,636 | 11 |
| Attack proposals | 16 | 40 |
| Contact episodes with a hit | 13/221 | 34/209 |

Four matches improved, three tied their original score and one worsened.
This is an exploratory test on the validation matches already used to
choose the model. It does not measure held-out generalization or the
effect of training with this mask. Run it from the repository root with
the following command.

```sh
python runs/erl-rev10-pilot/behavior-audit/reproduce.py --pivot-mask
```

Both replay and mask experiments used inference only. The later revision 11
profile adopts the fixed reference selection panel described above.

### Additional initialization seeds

The same inference-only change was repeated on the generation-two champion
for each of the other two initialization seeds. Each comparison reused its
own eight fixed validation matches, including both seats and both reference
opponents. All runs used revision 10 as the control so that the later
revision 11 rule does not affect the comparison.

| Initialization seed | Original score | Cue-directed score | Better / tied / worse |
| --- | ---: | ---: | ---: |
| 42 | −0.096 | −0.044 | 4 / 3 / 1 |
| 43 | −0.318 | −0.135 | 7 / 0 / 1 |
| 44 | −0.125 | −0.089 | 4 / 2 / 2 |
| All | −0.180 | −0.089 | 15 / 5 / 4 |

This comparison combines removing drone pivots and restricting other
pivots to cues. It cannot isolate either change. Revision 11 adopts only
the drone rule at the engine level. The cue rule for other unit types
remains an inference experiment. Additional outputs are
`pivot-mask-inference-43.json` and `pivot-mask-inference-44.json`.

```sh
python runs/erl-rev10-pilot/behavior-audit/reproduce.py --pivot-mask 43
python runs/erl-rev10-pilot/behavior-audit/reproduce.py --pivot-mask 44
```
