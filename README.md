# GMCS

GMCS is an academic research project for comparing decentralized, centralized and
hierarchical decision-making in a fictional grid-based strategy game. The initial
release produces a **paired trial plan**. Each replicate assigns the same scenario
seed to every selected architecture and a separate policy seed to each one.
The plan contains assignments only. Gameplay and learning are future milestones.

## Install and run

Use Python 3.11 or newer. In a terminal, clone the repository and create an
isolated Python environment for its dependencies.

```sh
git clone https://github.com/HThomasH/GMCS.git
cd GMCS
python3 -m venv .venv
```

In PowerShell, activate it with `.\.venv\Scripts\Activate.ps1`. On Linux or
macOS, use `source .venv/bin/activate`. From the repository root, install the
package and development tools, print the example plan, and run the test suite.

```sh
python3 -m pip install -e ".[dev]"
python3 -m gmcs configs/example.yaml
python3 -m pytest
```

The example prints six JSON records, one per line, covering two replicates and
three decision modes. Within each replicate, compare the `scenario_seed` fields
to check pairing. Edit the YAML to change the grid dimensions, root seed,
replicate count or modes. Grid dimensions describe the planned game input.
Generating a plan does not allocate a grid.

For use as a library, install with `python -m pip install .`. The base
dependencies are NumPy and PyYAML. The `learning` extra declares PyTorch for
future learning modules (`python -m pip install -e ".[learning]"`).

## Google Colab

In a fresh Python 3.11+ Colab runtime with repository access, run this cell.
The editable install makes GMCS available to the notebook kernel. A CPU runtime
is sufficient.

```python
!git clone https://github.com/HThomasH/GMCS.git
%cd GMCS
%pip install -e ".[dev]"
```

In a second cell, use the same API as the terminal entry point.

```python
from gmcs.config import load_config
from gmcs.experiments import plan_trials

config = load_config("configs/example.yaml")
trials = list(plan_trials(config))
print(trials[0])
```

## Project map

| Location | Purpose |
| --- | --- |
| [src/gmcs](src/gmcs/) | Typed component interfaces, configuration and reproducible trial planning |
| [configs/example.yaml](configs/example.yaml) | Complete example experiment |
| [tests](tests/) | Configuration, component boundaries and headless smoke tests |
| [Architecture](docs/architecture.md) | Dependency directions, design trade-offs and experimental controls |
| [Gameplay specification](docs/game_specification.md) | Authoritative home for approved mechanics and open game questions |
| [Contributor guidelines](AGENTS.md) | Permanent development and research practices |
