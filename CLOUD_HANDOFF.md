# GMCS cloud handoff

GMCS is a research simulator for comparing decentralized, centralized and
hierarchical decision-making in a fictional grid-based strategy game.
This guide is the entry point when continuing from a new computer or a new
ChatGPT project. The [GitHub repository](https://github.com/HThomasH/GMCS)
contains the source, tests, configuration and decision history. See the
[GitHub releases page](https://github.com/HThomasH/GMCS/releases) for
available data, model weights and replay archives.

## Set up the new ChatGPT project

Connect the repository `HThomasH/GMCS` if the new project has a GitHub
connection. Otherwise, give it the public repository URL or upload the
[source ZIP of the main branch](https://github.com/HThomasH/GMCS/archive/refs/heads/main.zip).
Paste this into the project instructions.

> This project continues GMCS from https://github.com/HThomasH/GMCS.
> Start by reading CLOUD_HANDOFF.md, AGENTS.md and continuity.md.
> Use docs/game_specification.md for gameplay and docs/architecture.md for
> module boundaries. Ask me before changing an approved gameplay rule or
> starting a full training campaign. Use revision 11 of Les Trois Passes for
> the current research work and read docs/rev11_imitation_audit.md for the
> completed comparison and next experiment proposal. Keep source and
> documentation in English. Reply to me in French. Work directly unless I
> explicitly request delegation. Record new decisions in continuity.md and
> keep reproducibility artifacts in persistent storage.

## Current research state

Use the [revision 11 profile](configs/individual_rev11_imitation.yaml)
for the current setup. Les Trois Passes is a fixed 32 × 32 map. Both
teams deploy four tanks, two ships and two drones. A game lasts at most
360 half-second ticks. The positional pivot action is available to tanks and
ships. A drone changes orientation through movement and has 360-degree vision.
Use [the unit catalog](configs/units_rev10.yaml) and
[the gameplay specification](docs/game_specification.md) for exact mechanics.

The completed imitation-only audit trained on 36 games of scripted
`ContactPursuitPolicy` across independent roots 42, 43 and 44. A predetermined
warm roster per root then played eight games against the teacher with
seats swapped. It scored −0.059 overall with six wins, two draws and
16 losses. First sightings were comparable. The student fired on 213 of
446 legal decisions and closed the distance on 45% of resolved moves
while observing a target outside range. The teacher took all its legal
shots and had a 99% closing rate. See [the audit](docs/rev11_imitation_audit.md)
for counts, limitations and the full proposal.

On 26 December 2026 the user chose a different next direction: learned units
that start from the rule-based behavior and train away from it. See
[the rule-initialized profile](docs/individual_rule_residual.md). On 28
December the base became the stronger tactical policy, trained with PPO. See
[the tactical PPO profile](docs/individual_tactical_ppo.md). Its pilot ended level with
the tactical policy. The longer run of 160 generations beats it with all four roots, but became
weaker than it against the pursuit policy. A run with varied opponents
was prepared, then paused to improve the scripted base first: see
[the squad policy](docs/squad_policy.md). Training from that policy is now approved, with a
compiled simulator: see the last two sections of docs/individual_tactical_ppo.md. The earlier proposal below is kept for reference.

The earlier proposed experiment was a short supervised comparison with more
legal-shot and visible-out-of-range examples per minibatch. If that
produces a credible starting policy, the proposed first large run is
evolution-only from imitation with three roots and 30 reported
generations. The design reserves a fixed selection panel, separate fresh
validation and a sealed final test. Checkpoints for any later PPO
comparison must start from the same warm weights. The exact transfer
between budgets and the sealed-test schedule still need implementation.
Full evolution, PPO and the final test are pending the user's approval.

## Run in a cloud terminal

On Linux or macOS with Python 3.11 or newer, run the following in a
terminal.

```sh
git clone https://github.com/HThomasH/GMCS.git
cd GMCS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,learning]'
python -m gmcs configs/example.yaml
python -m pytest
```

In Colab, clone into the runtime, change to the checkout directory and
install `.[learning]` with `%pip install -e '.[learning]'`. Store outputs
on persistent storage before the runtime disconnects. The
[imitation guide](docs/individual_imitation.md) has the individual
experiment commands. On Windows, use `python` for `python3` if that is
how your interpreter is installed.

## Get the data and replays

When the handoff archives are available, extract each ZIP at the root of
the cloned repository. This restores the original `runs/` paths quoted
in the reports.

| Asset | Contents |
| --- | --- |
| `gmcs-rev11-imitation.zip` | All three demonstration datasets, their manifests, the four warm rosters per root, exact source archives, metrics, and the two standalone HTML replays for seed 42. |
| `gmcs-research-history.zip` | Revision 10 pilot checkpoints, metrics, replay audit and archived source, earlier ERL and fixed-map pilot results, rule-based comparisons and project benchmarks. |
| `SHA256SUMS.txt` | File checksums for both ZIPs. |

Open `runs/individual-rev11-imitation-audit/seed-42/pair-1-student-side-1.html`
in a browser to see the student win. The seat-zero replay is a draw.
The files contain the full match and require no server.

You can regenerate the current seed-42 comparison directly from the
repository with these commands. This repeats the completed supervised
audit and its validation games.

```sh
python scripts/rev11_imitation_prepare.py 42 --output runs/cloud-reproduction
python scripts/rev11_imitation_evaluate.py 42 --output runs/cloud-reproduction
```

Restore the exact source and configuration bytes before reusing a
historical checkpoint or dataset. A checkout can differ from the
recorded bytes because of newer code or line endings.

```sh
python scripts/restore_experiment_source.py \
  runs/individual-rev11-imitation-audit/seed-42/warm \
  --output runs/restored-rev11 --profile individual_rev11_imitation.yaml
PYTHONPATH="$PWD/runs/restored-rev11/src" python scripts/rev11_imitation_evaluate.py 42 \
  --config runs/restored-rev11/configs/individual_rev11_imitation.yaml \
  --checkpoint runs/individual-rev11-imitation-audit/seed-42/warm/post-imitation.pt \
  --output runs/replay-check --replay-pair 1
```

The checkpoint loader verifies hashes and profile compatibility. For an
exact training resume, use the archived software environment settings
from each run manifest. Cross-platform execution and historical
byte-for-byte replay are separate checks. The archived replay is the
reference for the original artifact.

## Repository map

- [Continuity and decision history](continuity.md)
- [Gameplay specification](docs/game_specification.md)
- [Architecture and information boundaries](docs/architecture.md)
- [Revision 11 imitation audit and proposed budget](docs/rev11_imitation_audit.md)
- [Imitation configuration and commands](docs/individual_imitation.md)
- [Rule-initialized learning and pilot protocol](docs/individual_rule_residual.md)
- [Revision 10 behavior audit](docs/rev10_pilot_behavior.md)
- [Repository working instructions](AGENTS.md)
