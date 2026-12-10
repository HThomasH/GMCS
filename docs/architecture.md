# GMCS architecture — Phase 1

## Research intent

The independent variable is the decision architecture at execution time:
decentralized (local decisions), centralized (one joint decision maker), or
hierarchical (decisions and coordination at multiple levels). These are experimental
conditions, not implemented algorithms. Training organization is a separate
variable: centralized training with decentralized execution is possible in principle
and must not be conflated with centralized execution.

## Package boundaries

Each row names the owning module and its intended interface, **not an implemented
game API**. Concrete signatures and value types are deferred until the game
specification is approved.

| Module | Responsibility / prospective boundary | Allowed internal dependencies |
| --- | --- | --- |
| `config` | Load validated versioned experiment settings | None |
| `randomness` | Explicit named NumPy RNG factory | None |
| `contracts` | Shared passive value types and protocols (future) | None |
| `environment` | State, ownership, snapshot representation | contracts |
| `rules` | Validate intents; resolve transitions and termination | contracts, environment |
| `observations` | Produce authorized observations or messages from state | contracts, environment |
| `policies` | Map authorized views and policy state to intents | contracts |
| `rewards` | Map transition/outcomes to learning signal | contracts, environment |
| `simulation` | Compose a policy-agnostic environment step/reset | contracts, environment, rules, observations, rewards |
| `training` | Optimize policies using simulation samples | contracts, simulation, policies, config, randomness |
| `evaluation` | Fixed-policy evaluation, logging and metrics | contracts, simulation, policies, config, randomness |
| `visualization` | Read-only presentation of snapshots/records | contracts |
| `experiments` | Wire all components, resolve settings and own RNGs | All other modules |

An allowed dependency is permission, not an obligation. Every module may use
appropriate standard-library and third-party libraries; only learning-specific
implementations should import PyTorch. The root package imports nothing eagerly.
Do not place domain logic in `contracts`; avoid importing concrete modules through
the root package. The dependency table is acyclic.

## Future runtime data flow

```text
experiment composition root -> simulator, observation builder, policy, evaluator
authoritative state -> observation builder -> authorized view -> policy -> intent
state + intents + environment RNG -> rules -> transition + next state
transition -> reward calculator -> learning signal
transition/records -> evaluator -> metrics
snapshot/records -> visualization (optional, read-only)
```

The simulator wires rules, observation generation and reward calculation, but never
requires a policy implementation. Training/evaluation own the episode loop and
pass intents to the simulator. The composition root supplies configured parameters
and independent RNGs. The contract types will define explicit ownership and avoid
aliasing mutable NumPy arrays into policy-facing observations. Policies must not
import environment state or rules; information needed for legal action choice must
be supplied through the approved observation/action interface.

## Implemented foundation interfaces

- `load_config(path: str | Path) -> ExperimentConfig`: strict YAML using a safe
  loader, duplicate-key rejection and immutable typed configuration; schema 1
  specifies seed, execution mode and a reserved empty gameplay mapping.
- `make_rng(seed: int, stream: str) -> numpy.random.Generator`: independent
  reproducible PCG64 stream derived from the root seed and SHA-256 namespace.
  Each call starts a new generator. Hold and pass it explicitly rather than
  calling repeatedly within a trajectory. Use stable IDs (e.g.
  `scenario/7/terrain`, `environment/episode/7`, `policy/episode/7/agent/3`).
  Shared scenario/environment streams should not incorporate mode if conditions
  are meant to be paired. Policy streams may encode condition and agent IDs.
  Equal seeds across conditions do not guarantee paired event draws when
  trajectories diverge; address this in the experimental protocol.

## Decisions and trade-offs

| Decision | Rationale / cost |
| --- | --- |
| src-layout and setuptools | Tests exercise the installed package rather than accidental root imports; requires an editable install or built wheel. |
| NumPy core plus optional PyTorch | Lightweight CPU/Colab simulation and swappable policies; tensor conversion boundaries must be designed later. |
| Plain typed config and YAML | Readable, strict, few dependencies; explicit migration needed when the schema grows. |
| Named RNG streams instead of global seeding or sequential spawning | Stable with respect to component initialization order; requires stable namespace discipline and recorded versions. |
| Separate authoritative state, rules, views and policies | Supports fair comparisons, isolation and alternate controllers; adds explicit data/ownership boundaries. |
| No Gymnasium/PettingZoo interface yet | Avoid premature action/observation constraints; adapters can be implemented later when justified. |
| No GUI or training driver yet | Prevents coupling and misleading stubs; no end-to-end episodes can run at this stage. |
| Version ranges for development; exact resolved environments for experiments | Portable installation, particularly in Colab; version ranges alone are insufficient to reproduce published results. |

## Experimental controls to define

Lock the game version, scenario distribution, initial states, action schedule,
termination rules and metrics across modes. Define information/communication
allowances explicitly (including costs, if varied); separate training structure
from execution structure. Specify comparable action opportunities, training and
inference budgets, agent counts and policy capacity, paired evaluation scenarios,
number of seeds, uncertainty intervals and held-out evaluation. Training reward
is not automatically the scientific outcome metric. Record complete run metadata
and do not tune on test scenarios.

## Open questions before concrete implementation

1. What are the grid topology, coordinate convention, state schema and ownership?
2. Which actors, actions, simultaneous/sequential resolution, invalid-action and
   termination semantics are authoritative?
3. What information and communication are available at each decision level?
4. Which parameters belong to game configuration versus the experimental protocol?
5. What reward and metrics, fairness criterion and statistical analysis are appropriate?
6. Which serialization/checkpoint and performance requirements are warranted?
7. Do interoperability adapters or human control become necessary later?

Resolve gameplay questions in the game specification, and experimental choices in
a versioned protocol. A license is intentionally not selected without the author's
decision. GPU/PyTorch reproducibility and actual Colab execution are future checks.
