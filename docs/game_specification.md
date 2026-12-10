# Gameplay specification

**Status — foundation draft.** This document owns the semantics of the original
fictional grid game used in GMCS experiments. A gameplay decision becomes
authoritative here before a rule, generator or policy relies on it.

## Agreed scope

The environment is grid-based. Each experiment supplies positive integer row
and column counts. The example uses an 8 × 8 grid solely as an input to a trial
plan. The simulator will use the same game dynamics for decentralized,
centralized and hierarchical decision makers. Each mode's information access
will be declared explicitly in the experiment protocol.

## Decisions awaiting specification

| Area | Question an implementation needs answered |
| --- | --- |
| Grid and initial state | What do coordinates mean? Which cells are adjacent, and what happens at an edge? Which state fields define an initial scenario? |
| Terrain | Which cell properties exist and which constraints make an input scenario valid? |
| Actors | What identifies an actor, who can control it, and how is ownership represented? |
| Timing and actions | Who may act, when are intents collected, and how are conflicts or invalid actions resolved? |
| Observation | What may each perspective observe, retain and communicate at each decision point? |
| Randomness | Which events consume random draws, and which events must match across paired trials? |
| End of episode | Which terminal outcomes exist? How does an externally imposed time limit affect measurement? |

Training objectives and evaluation metrics will refer to named game outcomes.
They have separate owners in the architecture so changes to a learning objective
can be studied while keeping game dynamics fixed.

## Accepting a rule

Document the relevant state and inputs, units and valid ranges, the exact
transition or observation, and the behavior at boundaries. Give at least one
worked example with an expected result that a deterministic test can check.
For changes affecting existing experiments, record the specification revision
and whether earlier results can still be compared.
