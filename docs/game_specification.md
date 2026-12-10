# GMCS gameplay specification

**Status: draft skeleton — no gameplay decisions approved.**

This document is the authoritative source for the future original fictional
grid-based game. All mechanics below remain undecided. Code and tests must follow
the approved specification; configuration cannot silently define new mechanics.

## Scope and invariants

- Fictional grid-based strategy environment for controlled multi-agent research.
- The same game rules and state transition semantics apply to all decision modes.
- Decision architecture is distinct from game mechanics, and observations must
  expose explicitly authorized information only.
- Headless execution and seeded repeatability are requirements.

## Specification sections to resolve

| Section | Required decisions |
| --- | --- |
| World representation | Grid shape, topology, coordinates, boundaries and state fields |
| Terrain | Cell types, generation constraints and scenario inputs |
| Actors and ownership | Actor types, identities, teams, hierarchy if relevant, state attributes |
| Time | Tick/turn semantics, action timing and ordering |
| Actions | Intent vocabulary, legal preconditions and invalid-action semantics |
| Transition rules | Conflicts, interactions, stochasticity, state invariants |
| Information | Visibility, observation contents, memory and communication |
| Episode lifecycle | Initial conditions, reset, termination and truncation |
| Outcomes | Win/loss/draw or other outcome definitions |
| Configuration | Parameter types, defaults, valid ranges, schema versions |
| Conformance | Worked examples, boundary cases and exact expected transitions |

Rewards and scientific evaluation metrics are separate from gameplay outcomes and
will be defined in dedicated documents once the research protocol is agreed.

## Change control

For each approved mechanic, record its semantic rule, data/parameter types,
units and bounds, edge cases, examples and tests. Change the spec before or
alongside code changes, and document compatibility and experiment impact.
Until approved, do not implement gameplay, terrain generation or policies.
