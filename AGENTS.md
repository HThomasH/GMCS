# Development guidelines for GMCS

Follow these project-local guidelines. ECC workflows do not apply to GMCS.
Write source code, examples and documentation in English.

## Collaboration and continuity

- Work directly by default. Delegate only when the user explicitly requests it.
  When authorized, use models smaller than the principal model and respect
  the user's preference for Sol for project implementation. The principal agent
  verifies and reviews their work.
- On resuming work, read `continuity.md` before proceeding. Keep it current as
  decisions, results, blockers and next steps change. Clearly distinguish
  user-approved decisions from proposals awaiting validation.
- For a fresh cloud session, read `CLOUD_HANDOFF.md` alongside `continuity.md`.
- To connect or publish through another service, prefer its GitHub integration to an access token.

## Changing behavior

- Record gameplay decisions in `docs/game_specification.md` before implementing
  them. Add a worked example and a conformance test with each approved rule.
- Keep state storage, transitions, observation access, policies, reward signals,
  training, evaluation and rendering in their designated modules. Document any
  change in dependency direction in `docs/architecture.md` and test the boundary.
- A policy receives only the view authorized for its decision maker. Prevent
  shared mutable arrays from giving a policy write access to authoritative state.
- Keep the base package runnable on a CPU without a display. Confine PyTorch to
  optional learning implementations. Avoid I/O and process-wide seeding on import.

## Changing experiments

- Treat configuration and seed derivation as public research interfaces. Validate
  inputs at load time. Version incompatible changes and record their effect on replay.
- Pair conditions by replicate. Keep the scenario seed independent of the mode
  list and its order. Pass owned generators to stochastic components.
- Specify observation access, communication, training budget, evaluation metrics
  and held-out scenarios before interpreting a comparison. Keep training rewards
  separate from the outcomes reported in a paper.
- Archive the input YAML, trial plan, Git revision, Python and resolved dependency
  versions with results. Keep generated data and checkpoints outside source control.

## Verifying changes

Install the development extra and run `python -m pytest` for the full suite.
Run `python -m ruff check .`, `python -m build` and the headless example in the
README for releases or package changes. Review any delegated changes before integration.
