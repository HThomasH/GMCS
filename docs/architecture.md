# GMCS architecture

GMCS compares where decisions are made in a fictional grid game. A controlled comparison needs a shared world, rules, and measurement procedure. Whether groups also receive different information, compute budgets, or rewards is a separate experimental choice. Record such differences explicitly before interpreting results.

## Module boundaries

All module names below are relative to `gmcs`. The table specifies ownership and the direction of internal dependencies. External NumPy and PyYAML dependencies are declared in `pyproject.toml`.

| Module | Responsibility and public entry point | Internal imports today |
| --- | --- | --- |
| `config` | Read a YAML file at the application boundary and return a frozen, typed configuration via `load_config`. | None |
| `randomness` | Derive a local NumPy generator for a named subsystem and replicate from a root seed. | None |
| `state` | Own authoritative data records. `Transition` holds the before-state, applied actions, and after-state. The board representation is open. | None |
| `rules` | `Rules.initial_state` and `Rules.advance` define where state is created and transformed. A future implementation receives game settings at construction. | None |
| `observations` | `ObservationModel.observe` projects state into the information available to one decision recipient. | None |
| `policies` | `Policy.decide` takes the recipient's observation and an explicit random generator. The decision type can vary by role. | None |
| `rewards` | `RewardModel.score` maps a completed transition to feedback. | `state` |
| `training` | Reserved for future optimization and PyTorch adapters. | None |
| `evaluation` | Reserved for future experimental comparisons and metrics. | None |
| `visualization` | `Renderer.render` is an optional read-only consumer of a state snapshot. | None |
| `__main__` | Headless configuration check, available through `python -m gmcs`. | `config` |

## Composition and information flow

A future runner will bind a config to implementations and own the mutable random generators. At a decision point it will obtain observations from a state snapshot, pass each permitted view to its policy, assemble the decisions that the rules accept, then request the next state. It can wrap the inputs and result in a transition for reward and evaluation consumers. Training, evaluation, and visualization may consume lower-level interfaces. Lower-level modules must never import these consumers. The runner and the procedure for assembling decisions are deferred until the game specification defines turn timing.

The observation boundary is also the boundary for a future human controller. A controller can satisfy the policy interface using the same view as an automated participant. Centralized, decentralized, and hierarchical modes select future decision wiring. Mode selection alone grants no extra state access. A privileged diagnostic renderer must remain outside the controller's inputs.

## Design choices and costs

- **Flat modules and typed protocols.** Each responsibility has an importable home. Structural typing permits a small test double or alternative implementation without framework subclasses. Generic state, observation, action, and reward types defer tensor layouts and cardinality decisions. Concrete representations will require additional validation when defined.
- **Snapshot ownership.** A frozen transition stores references without copying a NumPy board on every step. Producers must preserve retained snapshots, and consumers must treat them as read-only. Choose an array ownership and copy strategy when the first concrete state is specified, and test mutation isolation at that point.
- **Validated configuration at the edge.** Explicit keys catch misspelled experiment parameters. Adding a parameter requires updating the schema, example, and tests together. The example dimensions are a configuration fixture.
- **Independent random streams.** Seed, replicate, and a stable subsystem identifier determine a NumPy PCG64 stream. The environment can therefore receive identical streams across decision modes even when policies consume different numbers of draws. Matching streams do not guarantee identical events once trajectories or rule call schedules diverge. Replay also requires matching code, dependencies, and configuration.
- **Optional learning stack.** The base package runs on CPU and has no display dependency. The learning extra makes PyTorch available for future training; device choice and deterministic PyTorch execution belong with the first learner.
- **One package across local execution and Colab.** Editable installation gives tests and notebooks the same imports. The package specifies compatible dependency ranges. Record exact package versions, platform, configuration, replicate and commit for each published experiment.

## Decisions awaiting a specification

The gameplay questions are tracked in [the game specification](game_specification.md). Before comparing architectures, specify which information and compute constraints are matched, which factors vary, how training and evaluation seeds are separated, and how independent replicates and uncertainty will be reported. No research conclusion follows from validating this scaffold.
