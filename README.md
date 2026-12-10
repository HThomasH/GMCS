# GMCS

GMCS is an academic multi-agent learning research project using an original fictional
grid-based strategy game as a controlled experimental environment. Its objective is to
compare decentralized, centralized and hierarchical decision-making while preserving
the same underlying game dynamics and measuring relevant differences in information
access, coordination, learning and execution costs.

## Status

**Phase 1: repository foundation only.** Configuration, reproducible random streams,
package boundaries and tests are implemented. No playable game, terrain generator,
decision policy, reward formula, trainer, evaluator or renderer exists yet.

## Installation

Python 3.11 or newer is required. From a terminal:

```bash
git clone https://github.com/HThomasH/GMCS.git
cd GMCS
python -m venv .venv
```

Activate the environment (`source .venv/bin/activate` on Linux/macOS, or
`.venv\Scripts\Activate.ps1` on Windows PowerShell), then:

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
python -m build
```

For future learning work, install `python -m pip install -e ".[dev,learning]"`.
Choose the appropriate PyTorch CPU/CUDA distribution for the runtime; the simulation
does not require or import PyTorch. The project metadata is the dependency source
of truth. For reported experiments, archive the exact resolved package versions,
Python version, hardware/backend, Git revision and resolved configuration.

## Google Colab

In a Python notebook cell (Python 3.11+ runtime):

```python
!git clone https://github.com/HThomasH/GMCS.git
%cd GMCS
%pip install -e ".[dev]"
!python -m pytest
```

For future learning, use the runtime's compatible PyTorch installation or install the
learning extra. Restart the notebook runtime if an imported dependency changes.
The package does not require a display, network access during execution, a GPU,
or notebook-specific APIs.

## Foundation smoke example

```python
from gmcs.config import load_config
from gmcs.randomness import make_rng

config = load_config("configs/base.yaml")
rng = make_rng(config.seed, "environment/episode/0")
print(config.decision_mode.value)
print(rng.integers(0, 100, size=5))
```

Changing the decision mode is metadata only in this phase. Identical seeds and
stream names reproduce the same NumPy generator sequence in a fixed software
environment. Seed different components independently; do not rely on global RNGs.

## Repository map

- `src/gmcs/`: importable research package.
- `configs/`: versioned YAML experiment configurations.
- `tests/`: smoke, configuration, randomness and architecture tests.
- `docs/architecture.md`: responsibilities, dependency directions and design decisions.
- `docs/game_specification.md`: authoritative future gameplay specification.
- `AGENTS.md`: permanent development and research integrity guidelines.

Next milestone: specify the game before implementing its state or mechanics.
