# GMCS system audit

**Status:** historical review of commit `265984a`. The Python engine it describes was replaced by
[the simulator](architecture.md#the-simulator) and stays in [commit `bd62768`](https://github.com/HThomasH/GMCS/tree/bd62768).

## Assessment

The local simulator warrants use for integration tests, policy development and pilot episodes. The current match shows that two identical controllers can reproduce a symmetric draw. It does not establish that decentralized, centralized and hierarchical control have comparable decision rights, or that one organization performs better. The first two findings below should be resolved before interpreting such a comparison.

This audit covers the working tree based on commit `265984a`, including local changes and untracked modules. I performed the review and verification directly. The only new source-controlled deliverable intended by this audit is this report. Test, build and replay outputs were generated locally. No gameplay or policy change was applied.

## Findings and acceptance criteria

| Priority | Observed behavior and consequence | What would resolve it |
| --- | --- | --- |
| High | **The decision interfaces allow different actions.** In a two-tank probe, the attacker at (2, 2) had vision and interaction range 1. Its enemy at (2, 4) was absent from its report and its target mask. Both the direct unit and direct controller callbacks could request the enemy ID. When the enemy moved west, the attack hit and health went from 100 to 80. The modular action interface excludes this choice. Post-movement adjudication is consistent with the engine specification. The discrepancy arises when experimental conditions use different submission interfaces. | Use the same pre-step eligibility contract for all experimental policy entry points. Test the identical hidden-target example across all modes, including a subordinate contact seen only by a teammate. Explicitly decide whether a controller may pass targeting information across subordinates. Preserve the trusted scripted replay interface. [Session](https://github.com/HThomasH/GMCS/blob/bd62768/src/gmcs/session.py), [action masks](https://github.com/HThomasH/GMCS/blob/bd62768/src/gmcs/action_masks.py), [policy composition](https://github.com/HThomasH/GMCS/blob/bd62768/src/gmcs/policies.py) |
| High | **The three mode labels plan trials but do not execute three defined treatments.** The CLI emits seeds. The runner decides which observations, direct actions or goals, assignment edges and callbacks to use. The reference destination controller makes mostly per-unit decisions and coordinates destination reservations. A different wiring or controller algorithm changes the intervention being measured. | Specify the actor, inputs, outputs, decision frequency and budget for each condition. Execute the same scenario in each mode via an explicit runner and record the actual routing. Use the same subordinate policy and opponent where required by the hypothesis. [Planner](../src/gmcs/experiments.py), [session](https://github.com/HThomasH/GMCS/blob/bd62768/src/gmcs/session.py), [reference policies](https://github.com/HThomasH/GMCS/blob/bd62768/src/gmcs/reference_policies.py) |
| High for replication | **The audited executable differs from the committed revision.** The engine, session and match script are among the untracked files. A clean checkout at the reported HEAD cannot reproduce this audit. Locally built source and wheel distributions did succeed. | Archive a recoverable source snapshot and its identifier, resolved environment, YAML, trial seeds, time step, episode limit, controller mapping and submitted actions for published runs. [Reproducibility guidance](../AGENTS.md) |
| Medium | **The metric collector trusts the caller to align snapshots and events.** Passing the damaged final snapshot from the tank probe and an empty log produced a record of zero ticks, zero hits and health falling from 100 to 80. Contiguous event numbering alone cannot verify the endpoint or episode. | Bind snapshots and events to an episode/tick at the runner boundary, or collect them as a single trajectory. Add a negative control that mixes a prefix with a later endpoint. [Evaluation](https://github.com/HThomasH/GMCS/blob/bd62768/src/gmcs/evaluation.py) |
| Medium | **Legacy policy callbacks can still execute at a terminal time limit.** With a surviving actor, direct unit dispatch returned an action after termination. The engine correctly refuses another step. A runner that invokes these callbacks can still spend decision budget or consume policy randomness. | Apply a uniform terminal guard before callbacks or instruction delivery in the experimental interface. Check that the callback count and RNG state stay fixed after termination. [Session](https://github.com/HThomasH/GMCS/blob/bd62768/src/gmcs/session.py) |
| Low | **The replay's textual GOTO coordinates are transposed.** The public call `Goal.goto(4, 2)` stores the grid cell (row 2, column 4). The viewer prints the stored row first under the GOTO label. The map marker uses the correct grid cell. Also, `render_replay` accepts a version-1 object containing a single empty frame, despite the player requiring terrain, teams and frame fields. | Display GOTO as (x, y) or explicitly label grid coordinates. Validate required recording fields on import and test a non-diagonal destination and a missing-field recording. [Goals](https://github.com/HThomasH/GMCS/blob/bd62768/src/gmcs/goals.py), [player](../src/gmcs/replay_viewer.html), [renderer](../src/gmcs/visualization.py) |

## Subsystem checks

| Area | Verification and scope |
| --- | --- |
| Configuration and trial planning | Loaded the version-2 example. The CLI emitted six trials, with one scenario seed per replicate across all three modes. Policy seeds differ by mode. The test suite also covers version 1, invalid YAML and mode reordering. No runner consumes a mode label automatically. |
| Terrain, deployment and state | Generated 30 maps at sizes 16, 33 and 64 using seeds 0 through 9 and default densities. Regenerating each seed yielded an identical, rotationally symmetric map. All 30 passed the built-in topology and deployment validators and survived a JSON state round trip. Handcrafted and invalid-map cases are covered by the suite. |
| Movement, perception and interactions | The suite covers diagonal costs and corner clearance, swaps, vacancy chains, contested cells, cooldown boundaries, line of sight, the drone exception and simultaneous lethal interactions. The full demo additionally reconciled actual motion, observed contacts, hit damage and destruction with its tick events. |
| Episode engine | Ran 15 extra episodes on generated 16 × 16 scenarios, seeds 0–4, default composition, 0.5-second steps, 24-step limit. Each seed exercised autonomous rule agents, a central direct-IDLE callback, and controller goals with rule-based units. Reversed the insertion order of every submitted batch on an independent engine. All states and events matched. The direct-IDLE condition checked wiring. These were deliberately short smoke runs and all reached a time-limit draw. |
| Information, memory and communication | Inspected per-observer projection and reset, stale sighting timestamps, current-contact masks, detached policy dispatch, and direct same-team assignment checks. Existing tests cover hidden-state perturbations, mutation attempts and rejected peer/cross-team instructions. Symmetric deployment still makes a counterpart's initial position inferable from a unit's own deployment under the published initialization rule. The architecture assumes trusted Python policy code and a trusted runner. |
| Scores, rewards and evaluation | Confirmed undiscounted score-delta rewards telescope in each of the 15 extra trajectories. The full demo and suite also exercise changing scores, wins, draws, zero-value teams and mutual destruction. Scores use both teams' combined starting value, so equal-start elimination gives a maximum winning score of +0.5. Outcome, learning signal and descriptive metrics have separate owners. |
| Policies and navigation | Reviewed the six decision/memory components, typed policy sharing, the three reference baselines and terrain-aware routing. The demo exercised all three unit types. A shared type bundle supports parameter reuse. A future recurrent learner would still need to manage additional per-instance learning state. |
| Replay, packaging and execution | Regenerated the 71-frame demo. Its JSON was byte-identical to the existing recording. Verified that rendering via the built wheel produced the same HTML, and opened it at tick zero in headless Chrome. Both distributions built offline. Ruff passed. The full suite passed with 228 tests and 5 subtests. Runtime was Windows, CPython 3.14.0, NumPy 2.5.5. Python 3.11, Colab, GPU and an actual learning loop were outside the executed checks. |
| Throughput | Engine benchmark with 24 units on 36 × 36, 100 warm-up ticks and three 500-tick repeats gave a median of 1,012.5 ticks/s. All outcome counts matched between repeats. Separately, three complete autonomous decision/step cycles on one default-size 64 × 64 map with eight units took 0.658 s in total. The workloads differ substantially. Training capacity needs an end-to-end benchmark with the intended policies and rollout lengths. |

## Implications for experimental design

- **Partial observation is meaningful, but deployment is predictable.** Static public terrain, mirrored deployment, public opposing composition and a known placement algorithm let agents infer some facts about unseen opponents. Use the same priors for all actors and define whether inferred positions can support actions.
- **Communication has a built-in advantage.** Vertical messages are instantaneous, with no modeled cost. A controller can inspect multiple direct reports. A comparison is meaningful if information pooling is the treatment, but controller compute, message volume and decision frequency should also be recorded. An additional command tier and trained policies remain future work.
- **One primary action per tick couples the clock to the decision problem.** A coarse step caps movement and attack opportunities and makes moving compete with attacking. A directional unit can only change heading by moving. Those are coherent game rules, but changing the time step or the controller cadence changes what coordination can achieve.
- **The current score rewards survival and destruction.** Nonlethal damage, scouting and reaching a goal carry no direct score change. A stationary team can draw against another stationary team. In the demo both drones disappear at tick 10 and both tanks at tick 19. The final change in the replay's active unit records occurs at tick 26, with 44 ticks remaining. The surviving ships finish on their assigned water cells, outside each other's interaction range. This is a legitimate draw. Report draws, time to contact, damage and activity alongside terminal score before attributing equal scores to equal coordination.
- **The demo is a regression case, not an estimator.** A mirror match on one island does not measure architecture quality. Predefine held-out maps, compositions and opponents, swap team sides, compare paired per-scenario differences and report uncertainty. Distinguish stochastic policy and engine randomness. Record decision calls and communication costs alongside survival metrics. Optimize training losses separately from these evaluation endpoints.

## Repeating the main checks

From the repository root in the audited environment:

```sh
python -m pytest -q
python -m ruff check .
python -m gmcs configs/terrain.yaml
python examples/rule_based_match.py --output runs/audit-match
python benchmarks/engine.py --ticks 500 --warmup-ticks 100 --repeats 3
python -m build
```

## Follow-up verification

The findings above describe the original audit. The follow-up exercised the
revised policy dispatch, pilot runner, metrics collector and replay renderer.

| Finding | Follow-up evidence |
| --- | --- |
| Decision rights | Direct unit and controller actions use the acting unit's tick-start mask. Conformance tests reject the hidden tank target across direct and modular dispatch, including a contact visible only to a teammate and a target hint in an assignment. The trusted joint action still hits when the target moves west into range. [Policy tests](https://github.com/HThomasH/GMCS/blob/bd62768/tests/test_policies.py) |
| Treatment execution | The runner used two 64 × 64 scenarios, three modes, both sides and three ticks per episode. The trace records controller calls, unit calls, goal instructions and actions. The central and hierarchical action batches matched within all four replicate-side groups for this deterministic reference policy. These short runs verify routing and its effect on execution costs under the pilot protocol. [Runner](https://github.com/HThomasH/GMCS/blob/bd62768/src/gmcs/runner.py) |
| Replication | The run archived both YAML inputs, the plan, source ZIP and SHA-256, Git revision, runtime and dependency versions, initial states, decision routing and submitted actions. The source ZIP passed its integrity check. Replaying all 12 action traces from their recorded initial states and engine seeds recovered the recorded action outcomes and final state digests. [Runner](https://github.com/HThomasH/GMCS/blob/bd62768/src/gmcs/runner.py) |
| Metric alignment | Conformance tests reject a log prefix paired with a later endpoint and mixed episode events. [Scoring tests](https://github.com/HThomasH/GMCS/blob/bd62768/tests/test_scoring.py) |
| Terminal dispatch | Conformance tests cover tick-zero and time-limit termination. Direct, modular and controller callbacks remain uncalled, the policy generator state stays fixed and instruction updates are rejected. [Policy tests](https://github.com/HThomasH/GMCS/blob/bd62768/tests/test_policies.py) |
| Replay validation | The replay tests cover a non-diagonal GOTO and malformed recordings. The viewer prints the destination as (x, y). [Replay tests](../tests/test_replay.py) |

Run the pilot check from the repository root with a new output directory.

```sh
python -m gmcs.runner configs/terrain.yaml --output runs/audit-followup --max-steps 3
```
