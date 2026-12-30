# GMCS cloud handoff

GMCS is a research project that compares autonomous units with a team led by one AI
in a fictional grid-based strategy game.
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
> the current research work and read docs/individual_tactical_ppo.md for the
> current protocol and results. Keep source and
> documentation in English. Reply to me in French. Work directly unless I
> explicitly request delegation. Record new decisions in continuity.md and
> keep reproducibility artifacts in persistent storage.

## Current research state

Les Trois Passes is a fixed 32 × 32 map. Both teams deploy four tanks, two ships and two
drones. A game lasts at most 360 half-second ticks. The positional pivot action is available
to tanks and ships. A drone changes orientation through movement and has 360-degree vision.
Use [the unit catalog](configs/units_rev10.yaml) and
[the gameplay specification](docs/game_specification.md) for exact mechanics.

The user wants learned units that start from rule-based behavior and become clearly smarter
through reinforcement learning, not through hand-made changes. The work so far:

1. **Imitation only.** Networks trained to copy the pursuit policy stayed below it, at −0.059
   over 24 games. See [the audit](docs/rev11_imitation_audit.md), whose proposed follow-up was
   not launched.
2. **Corrections to the pursuit policy.** One root of three beat it. See
   [the rule-initialized profile](docs/individual_rule_residual.md).
3. **PPO from the tactical policy.** All four roots of the 160-generation run beat it, but became
   weaker than it against pursuit.
4. **PPO from the squad policy.** [The squad policy](docs/squad_policy.md) is the tactical policy
   plus two simple rules. All four roots beat it after 240 generations, without a confirmed
   success against every opponent. A run ten times longer beat it by more, but lost some
   strength against pursuit and did not beat every other network.
5. **More pursuit games and trained opponents.** Root 60 beats the squad policy, stays close to it
   against pursuit and beats all ten trained networks, confirmed on two more fixture sets. The
   other three roots do not. Every opponent took part in training, so an unseen one is still to be
   tried. Root 60 is the current reference.

6. **Centralized control against independent units.** One AI knows what all its units know and chooses every
   action. Both systems learn in a short pilot, which is too small to compare them. See
   [centralized control](docs/centralized_control.md).

Protocols and results of steps 3 to 5 are in [one document](docs/individual_tactical_ppo.md).
[The simulator](docs/architecture.md#the-simulator) is written in C and is the only version of the game.
[Continuity](continuity.md) records the latest decisions and next steps.

## Run in a cloud terminal

On Linux or macOS with Python 3.11 or newer and a C compiler, run the following in a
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
on persistent storage before the runtime disconnects. On Windows, use `python` for `python3` if that is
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

Restore the exact source and configuration bytes before reusing a
historical checkpoint or dataset. The scripts of that experiment are in
[commit `5bdcb9d`](https://github.com/HThomasH/GMCS/tree/5bdcb9d). A checkout can differ from the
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
- [Current training: protocols and results](docs/individual_tactical_ppo.md)
- [Centralized control against independent units](docs/centralized_control.md)
- [Squad policy, the scripted base](docs/squad_policy.md)
- [Revision 11 imitation audit and proposed budget](docs/rev11_imitation_audit.md)
- [Imitation protocol, whose code was removed](docs/individual_imitation.md)
- [Rule-initialized learning and pilot protocol](docs/individual_rule_residual.md)
- [Revision 10 behavior audit](docs/rev10_pilot_behavior.md)
- [Repository working instructions](AGENTS.md)
