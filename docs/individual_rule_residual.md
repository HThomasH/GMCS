# Learning from the rule-based behavior

> **History.** This experiment ran on the former Python engine. Its code, profiles and commands
> are in [commit `bd62768`](https://github.com/HThomasH/GMCS/tree/bd62768).

**Status:** complete. The third pilot stopped after two generations when the user chose the stronger
tactical policy as base. The current direction is [PPO from that policy](individual_tactical_ppo.md).

On 26 December 2026 the user asked for learned units that start with the
behavior of the rule-based units, then change it through training, and
that compete against the rule-based units. This profile implements that
request. The training budget, exploration rate and optimizer values below are
proposals. Two pilots followed. In the
[accumulated PPO pilot](#accumulated-ppo-pilot-results), one root of three produced
a policy that beats the rule on confirmation games. The other two did not.

## Starting behavior

`ContactPursuitPolicy` is both the starting behavior and the `pursuit`
opponent, so an even score is the natural baseline. The network does not
imitate the rule. At each decision the rule computes its own choice from the
same authorized unit report and mask, and the network adds a correction:

```text
prior(action)  = exploration / legal_actions
               + (1 - exploration) / rule_choices   if the rule allows the action
policy(action) = softmax(log(prior) + network_correction)
```

The rule can have several equally likely choices, such as every legal
direction while roaming. The correction and the value estimate are exactly
zero before training, so every initial roster plays the rule plus the
exploration rate. Illegal actions stay masked.

Worked example: a tank has three legal actions and the rule wants its one legal
shot. With `rule_exploration: 0.05` the shot starts at 0.95 + 0.05 / 3 = 0.967
and each alternative at 0.05 / 3 = 0.017. A correction of about
ln(0.967 / 0.017) = 4.1 in favor of an alternative makes it as likely as the
shot. Training can therefore override any legal rule choice.

Exploration must be above zero, since PPO only learns from actions it tries.
It applies in every match, including fitness, validation and test.

## Training

Both existing mechanisms change the correction. PPO applies gradient descent to
fresh matches, and evolution mutates network weights. The goal head stays frozen
and unused. Rules, team score reward, observations, `contact_mix_v2` opponents
and seed streams are those of the
[revision 11 imitation profile](individual_imitation.md). There are no
demonstrations and no warm-start checkpoint.

[`configs/individual_rev11_residual.yaml`](https://github.com/HThomasH/GMCS/blob/bd62768/configs/individual_rev11_residual.yaml)
is experiment version 5. It adds `execution_mode: rule_residual` and
`rule_exploration`, a number strictly between zero and one. Exported heads carry
both values, and loading a head under another regime or rate fails. A head is
only meaningful together with the rule that supplies its prior.

```sh
python -m gmcs.individual configs/individual_rev11_residual.yaml --evaluate-only --output runs/residual-start
python -m gmcs.individual configs/individual_rev11_residual.yaml --until 1 --output runs/residual-check
```

## Checks before any campaign

These are development checks with ad hoc seeds, not learning evidence.
Refactoring the rule to expose its choices preserved every action in two
complete pursuit self-play games compared with the previous source.

The untrained policy played 24 games per rate against `pursuit`, 12 seeds in
both seats. All rates are compatible with an even score.

| Exploration | Mean score | Standard error | Wins / draws / losses |
| ---: | ---: | ---: | ---: |
| 1e-9 | +0.007 | 0.013 | 9 / 8 / 7 |
| 0.02 | +0.014 | 0.014 | 12 / 5 / 7 |
| 0.05 | -0.010 | 0.016 | 9 / 3 / 12 |
| 0.10 | +0.002 | 0.015 | 9 / 6 / 9 |

One PPO update on six games against `pursuit` gave these mean changes in action
probability (total variation distance).

| Learning rate | Epochs | Tank | Ship | Drone |
| ---: | ---: | ---: | ---: | ---: |
| 0.003 | 2 | 0.009 | 0.019 | 0.027 |
| 0.003 | 20 | 0.028 | 0.049 | 0.068 |
| 0.01 | 20 | 0.070 | 0.051 | 0.082 |

The imitation profile's two epochs barely move the policy, so this profile uses
20. This measures how far the behavior moves, not whether it improves.

One complete generation with root 7 took 260 seconds of CPU for 48 games. The
PPO candidate scored -0.026 on the eight selection games against -0.008 for the
untrained roster, so selection kept the untrained roster. The three untrained
members scored identically, as expected from their equal starting behavior.

## Approved pilot protocol

On 26 December 2026 the user approved a pilot of three roots (42, 43 and 44)
with ten generations each, using
[`configs/individual_rev11_residual_pilot.yaml`](https://github.com/HThomasH/GMCS/blob/bd62768/configs/individual_rev11_residual_pilot.yaml).
The following was fixed before launch.

- Budget: 48 games per generation and a 16-game final test per root, 1,488
  games in total. The user approved the exploration rate, PPO epochs and pursuit
  starting behavior for this pilot only.
- The policy under study is each root's generation-ten champion, chosen by the
  training fitness panel. Its reference is the same root's untrained `init-0`
  roster, taken from `generation-0.pt`.
- Afterwards, both policies play the same new fixtures in both seats: 24 seeds
  against `pursuit` and 8 against `random_attack`. These seeds are separate from
  every training, validation and test stream.
- Primary outcome: champion minus untrained mean score against `pursuit`, per
  root. Call it exploratory progress only if the average difference is positive
  and at least two of three roots improve. A champion that is still an untrained
  roster counts as a zero difference. Report every root.

## Pilot results

All three roots completed ten generations on 26 December 2026, about 50 minutes
each in parallel. Scores below come from the predetermined evaluation: 48 games
per policy and root against `pursuit`, and 16 against `random_attack`.

| Root | Champion | Untrained vs pursuit | Champion vs pursuit | Difference (SE) | Difference vs random attack (SE) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | `gen-10-1` | -0.009 | -0.002 | +0.006 (0.014) | -0.026 (0.011) |
| 43 | `ppo-5-2` | -0.015 | +0.004 | +0.018 (0.014) | +0.025 (0.021) |
| 44 | `ppo-3-2` | -0.016 | +0.004 | +0.020 (0.015) | -0.036 (0.026) |

The average difference against `pursuit` is +0.015 and all three roots are
positive, so the exploratory criterion is met. The evidence is weak. The
standard error over the 72 fixtures is 0.008, and the average difference against
`random_attack` is -0.013. Against `pursuit`, champions won 60, drew 29 and lost
55 of 144 games with a mean of +0.002. They are level with the rule, not better.
Untrained rosters won 45, drew 34 and lost 65.

Behavior changed little. On three development games per champion, average action
probabilities moved by 4 to 11 percent (total variation). No choice that the rule
made with over 90 percent probability was overridden, out of 8,041. The changes
are mostly in directions chosen while roaming.

Two properties of the protocol plausibly limit learning. Selection uses eight
fixed games, whose noise is larger than the gains sought: root 43 kept a champion
at +0.073 in selection that scored -0.016 in validation. A PPO update is also
kept only when it beats that champion, so most updates were discarded: none was
retained after generation five. These causes have not been tested separately.

## Accumulated PPO pilot protocol

The user approved a second pilot on 26 December 2026. It asks what happens when
every PPO update is kept. The following was fixed before launch.

- [`configs/individual_rev11_residual_ppo.yaml`](https://github.com/HThomasH/GMCS/blob/bd62768/configs/individual_rev11_residual_ppo.yaml)
  trains one roster with evolution disabled, for 30 generations and roots 42, 43
  and 44. Each update starts from the previous one and nothing is selected or
  discarded. Every other learning value matches the first pilot.
- Budget: 24 games per generation and a 16-game final test per root, 2,208 games
  in total. The eight fitness games per generation are recorded but choose nothing.
- The policy under study is the generation-thirty roster, whatever its validation
  scores. An earlier checkpoint cannot replace it.
- The untrained and final rosters play fixture set 2, which no earlier experiment
  used: 48 seeds against `pursuit` and 8 against `random_attack`, in both seats.
- The primary outcome and criterion are those of the first pilot. Being better
  than the rule itself is a separate question, answered by the final roster's
  mean score against `pursuit`.

## Accumulated PPO pilot results

All three roots completed 30 generations on 26 December 2026, about 74 minutes
each in parallel. Each policy played 96 games per root against `pursuit` and 16
against `random_attack` on fixture set 2.

| Root | Untrained vs pursuit | Final vs pursuit (SE) | Difference (SE) | Final wins / draws / losses | Difference vs random attack (SE) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | -0.011 | -0.010 (0.007) | +0.001 (0.009) | 37 / 13 / 46 | -0.023 (0.022) |
| 43 | -0.004 | +0.021 (0.006) | +0.025 (0.009) | 50 / 18 / 28 | -0.010 (0.024) |
| 44 | -0.013 | -0.017 (0.007) | -0.004 (0.011) | 32 / 15 / 49 | +0.001 (0.020) |

The average difference is +0.008 with a standard error of 0.006 over 144
fixtures, and two of three roots are positive. The exploratory criterion is met
in the narrowest sense, since root 42 is indistinguishable from zero. The three
final rosters average -0.002 against the rule, with 119 wins, 46 draws and 123
losses. Accumulating updates did not produce a consistent improvement.

Keeping every update did move the behavior. On three development games per
policy, average action probabilities changed by 24 to 39 percent, and 261 of
8,027 clear rule choices were overridden. Pivots rose from 3 percent of actions
to 12, 13 and 15 percent, mostly in place of idling. Drones became less likely to
take a legal shot, from 0.95 to between 0.40 and 0.65. Those shared changes
appear in improving and non-improving roots alike, so they do not explain the
root 43 gain.

Root 43 was singled out after seeing these results, so its final roster was
checked again on fixture sets 3 to 6: 192 new games against `pursuit`. It scored
+0.030 (SE 0.006) with 99 wins, 33 draws and 60 losses, positive in all four
sets. The untrained roster scored -0.010 (SE 0.005) on the same fixtures, a
paired difference of +0.040 (SE 0.008). This particular learned policy beats the
rule it started from. The training method does so on one root of three, so it is
not yet reliable.

A later breakdown by seat shows that the gain comes entirely from the southern
start, seat 0. It pools the 288 games of fixture sets 2 to 6 and was not planned.

| Root 43 roster | Seat 0 vs pursuit (SE) | Seat 1 vs pursuit (SE) |
| --- | ---: | ---: |
| Untrained | -0.012 (0.006) | -0.004 (0.005) |
| Final | +0.065 (0.008), 108 / 7 / 29 | -0.011 (0.005), 41 / 44 / 59 |

The policy therefore learned something specific to one side of this fixed map,
not a general advantage. Report both seats for every later experiment.

## Larger-batch PPO pilot protocol

**Stopped after two of 30 generations, with no result.** The user chose to restart from
the stronger tactical policy.
The protocol below is kept as a record.

The user approved a third pilot on 28 December 2026. It asks whether four times
more games per update make learning consistent across roots. The following was
fixed before launch.

- [`configs/individual_rev11_residual_ppo16.yaml`](https://github.com/HThomasH/GMCS/blob/bd62768/configs/individual_rev11_residual_ppo16.yaml)
  matches the accumulated PPO profile except for 16 paired rollout trials per
  update, or 32 games instead of 8. The `contact_mix_v3` schedule repeats the
  existing mix of `random_attack`, `pursuit`, current and historical opponents
  four times. Its first block has the same trial seeds as the second pilot.
- Budget: roots 42, 43 and 44, 30 generations, 48 games per generation and a
  16-game final test per root, 4,368 games in total. The number of updates and
  optimizer steps is unchanged, so this pilot uses more simulation.
- The policy under study is again the generation-thirty roster. Untrained and
  final rosters play the unused fixture set 7: 48 seeds against `pursuit` and 8
  against `random_attack`, in both seats.
- The exploratory criterion is unchanged. Call the method consistent only if all
  three final rosters score above the rule, each by more than two standard
  errors. Report every root.

## Interpreting a campaign

Report the score against `pursuit` separately from `random_attack`, and compare
each trained champion with its untrained roster on the same fixtures. A standard
error near 0.015 for 24 games means that small gains need many more games.
Treat the root seed as the replicate and keep the final test sealed until the
protocol is fixed.
