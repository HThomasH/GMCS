"""Replay one game of a learned roster and record its frames, shots and choices.

The simulator plays the match again. Its score must equal the expected one.
"""

import argparse
import json
from pathlib import Path

import torch

from gmcs.actions import ActionKind
from gmcs.individual.experiment import load, opponents, trained_opponent
from gmcs.replay import ReplayRecorder
from gmcs.simulator import HOLD, MANEUVERS, Game

CHOICES = {"en": ("base", "waits", "advances", "regroups", "closes in", "steps back"),
           "fr": ("suit", "attend", "avance", "se regroupe", "s'approche", "recule")}
ORDERS = {"en": {"hold": "waits", "move": "moves", "pivot": "turns", "idle": "aims"},
          "fr": {"hold": "attend", "move": "se déplace", "pivot": "se tourne", "idle": "vise"}}


def word(mode, choice, action, language):
    """Name what a network chose, unless it follows its rule or shoots."""
    if not choice or action.kind is ActionKind.ATTACK:
        return None
    if mode == "command":
        return ORDERS[language]["hold" if choice == HOLD else action.kind.value]
    return CHOICES[language][choice]


def record(config, checkpoint, seed, opponent, side, language):
    if len(MANEUVERS) != len(CHOICES[language]):
        raise ValueError("Every maneuver needs a word")
    experiment = load(config)
    trained = trained_opponent(experiment, checkpoint)
    other, units = opponents(experiment)[opponent], experiment.scenario.units
    own = [unit.unit_id for unit in units if unit.team_id == side]
    brains = [(trained if unit.team_id == side else other)(unit.unit_type) for unit in units]
    game = Game(experiment.scenario.world, units, brains, seed=seed, side=side)
    recorder = ReplayRecorder(game, observers=[unit.unit_id for unit in units])
    choices, shots, mode = {}, [], experiment.architecture.execution_mode
    while not game.over:
        actions = game.decide()
        for unit_id in own:
            if unit_id in actions and (name := word(
                    mode, game.choice(unit_id), actions[unit_id], language)):
                choices.setdefault(game.tick, {})[str(unit_id)] = name
        for unit_id in game.step(actions):
            damage = experiment.scenario.specs[units[unit_id].unit_type].damage
            shots.append([game.tick, unit_id, actions[unit_id].target_id, damage])
        recorder.capture([i for i, a in actions.items() if a.kind is ActionKind.PIVOT])
    score = game.score if side == 0 else -game.score
    return score, {"replay": json.loads(recorder.to_json()), "shots": shots,
                   "choices": choices, "trained": side, "lang": language}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True, help="seed of the trial to replay")
    parser.add_argument("--opponent", default="fixed/squad")
    parser.add_argument("--side", type=int, choices=(0, 1), default=0)
    parser.add_argument("--score", type=float, help="expected score of the trained side")
    parser.add_argument("--names", nargs=2, required=True, metavar=("TRAINED", "OPPONENT"))
    parser.add_argument("--title", required=True)
    parser.add_argument("--intro", required=True)
    parser.add_argument("--lang", choices=tuple(CHOICES), default="en")
    a = parser.parse_args()
    torch.set_num_threads(1)
    score, data = record(a.config, a.checkpoint, a.seed, a.opponent, a.side, a.lang)
    if a.score is not None and score != a.score:
        raise ValueError(f"Expected a score of {a.score}, got {score}")
    data.update(names=a.names if a.side == 0 else a.names[::-1], title=a.title, intro=a.intro)
    a.output.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print("score", score, "ticks", len(data["replay"]["frames"]) - 1, "shots", len(data["shots"]))
