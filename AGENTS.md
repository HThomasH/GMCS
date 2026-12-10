# GMCS development guidelines

These instructions apply throughout the repository.

## Purpose and scope

- GMCS is an academic research project on decision architectures in an original
  fictional grid-based strategy environment. Favor experimental validity over feature count.
- Use English for source, identifiers, comments, docstrings, tests and documentation.
- Implement only the requested milestone. Do not invent gameplay mechanics or
  commit placeholder algorithms that appear functional.
- Treat `docs/game_specification.md` as the authoritative gameplay contract.
  Resolve ambiguities there before implementing behavioral changes. Record significant
  architecture decisions in `docs/architecture.md`.

## Architecture

- Maintain the dependency directions in `docs/architecture.md`; no circular imports.
- Keep environment state, rules, observations, policies, rewards, simulation,
  training, evaluation and visualization separate.
- Keep simulation NumPy-based and headless. Never import PyTorch into game-domain
  modules; introduce it lazily in learning-specific implementations.
- Policies consume only explicitly authorized observations and emit action intents,
  never mutate state or decide rule outcomes. Centralized and hierarchical access
  must be explicit, not an accidental exposure of ground truth.
- Keep the experiment composition root responsible for wiring concrete components.
  Prefer small typed interfaces and composition to deep inheritance or generic frameworks.
- Do not freeze data schemas, action spaces or an external RL framework API before
  the specification justifies them. Use clear types, units, ownership and invariants.

## Reproducibility and research integrity

- Pass explicit RNGs; no global random state or implicit reseeding. Give independent
  namespaces to scenarios, environment stochasticity, policies and learning.
- Version the config schema; reject unknown keys and invalid types. Keep game
  parameters distinct from policy/training/evaluation parameters as these are introduced.
- Before comparing modes, define matched scenario seeds, information access,
  action timing, computation/training budgets, outcome metrics and uncertainty.
  Do not assume centralized training implies centralized execution.
- Log exact config, seed/stream identifiers, commit, dependency versions, hardware
  and results. Do not claim cross-version/device bitwise reproducibility.
- Keep generated runs/checkpoints outside versioned source; never commit secrets.

## Workflow and validation

- Read the closest `.agent/CONTINUITY.md` at the beginning of each task; update it
  with dated outcomes, tests and unresolved questions before completing work.
- Make the smallest coherent change; review all code, including subagent contributions.
  Delegate only independent tasks with explicit module/file ownership and interfaces.
- Add deterministic tests for changed behavior and boundary failures. Run
  `python -m pytest`, `python -m ruff check .`, and `python -m build` for code changes.
  Report exact results and limitations honestly; never substitute a claimed run.
- Test headless workflows; keep Colab compatibility. Add dependencies only with
  a documented reason. Prefer `pyproject.toml` over duplicate dependency manifests.
- Review diff and preserve unrelated work. Synchronize authorized changes and the
  continuity entry to the project repository; never force-push or overwrite concurrent work.
