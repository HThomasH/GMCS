"""Replay one training game of a learned roster and record its frames, shots and choices.

The match is played again by the Python engine. Its score must equal the expected one.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from gmcs.actions import ActionKind
from gmcs.engine import PivotStatus
from gmcs.erl.collection import Trial
from gmcs.erl.population import Candidate
from gmcs.individual import matches
from gmcs.individual.command import HOLD, RULE, Commander
from gmcs.individual.experiment import load, opponents
from gmcs.individual.maneuvers import MANEUVERS
from gmcs.individual.policy import Agent, Roster
from gmcs.interactions import InteractionStatus
from gmcs.replay import ReplayRecorder
from gmcs.session import GameSession

CHOICES = {"en": ("base", "waits", "advances", "regroups", "closes in", "steps back"),
           "fr": ("suit", "attend", "avance", "se regroupe", "s'approche", "recule")}
ORDERS = {"en": {"hold": "waits", "move": "moves", "pivot": "turns", "idle": "aims"},
          "fr": {"hold": "attend", "move": "se déplace", "pivot": "se tourne", "idle": "vise"}}


class Recorded(GameSession):
    """A game session that also records frames and resolved shots."""

    latest = None

    def __init__(self, state, **options):
        super().__init__(state, **options)
        self.ids = [unit.unit_id for unit in state.units]
        self.shots = []
        self.recorder = ReplayRecorder(state, observers=self.ids, rules_revision=11)
        self._capture(state, ())
        Recorded.latest = self

    def _capture(self, state, pivoted):
        self.recorder.capture(state, tick=self.tick, outcome=self.outcome, pivoted_unit_ids=pivoted,
                              reports=[self.report_for_unit(uid) for uid in self.ids])

    def step(self, actions):
        result = super().step(actions)
        event = result.event
        for uid, status in event.outcomes.items():
            if status is InteractionStatus.HIT:
                damage = result.state.specs[result.state.get_unit(uid).unit_type].damage
                self.shots.append([event.tick, uid, event.actions[uid].target_id, damage])
        self._capture(result.state, [
            uid for uid, status in event.outcomes.items() if status is PivotStatus.PIVOTED])
        return result


def record(config, checkpoint, seed, opponent, side, language):
    experiment = load(config)
    experiment = replace(experiment, scenario=replace(experiment.scenario, native=False))
    saved = torch.load(checkpoint, weights_only=True)["population"][0]
    roster = Roster(experiment.architecture, 0, 0, experiment.scenario.specs)
    roster.load_state_dict(saved["weights"])
    if roster.fingerprint() != saved["fingerprint"]:
        raise ValueError("The checkpoint does not match its fingerprint")
    choices, follow, resolve = {}, Agent.maneuver_step, Commander.resolve

    def spy_order(leader, order, inputs, *rest):
        action = resolve(leader, order, inputs, *rest)
        if order != RULE and action.kind is not ActionKind.ATTACK:
            word = ORDERS[language]["hold" if order == HOLD else action.kind.value]
            unit_id = str(inputs.report.own_unit.unit_id)
            choices.setdefault(inputs.report.tick, {})[unit_id] = word
        return action

    def spy(agent, inputs, rng):
        action = follow(agent, inputs, rng)
        if agent.maneuver and action.kind is not ActionKind.ATTACK:
            word = CHOICES[language][agent.maneuver]
            choices.setdefault(inputs.report.tick, {})[str(agent.unit_id)] = word
        return action

    if len(MANEUVERS) != len(CHOICES[language]):
        raise ValueError("Every maneuver needs a word")
    with patch.object(matches, "GameSession", Recorded), torch.no_grad(), \
            patch.object(Agent, "maneuver_step", spy), \
            patch.object(Commander, "resolve", spy_order):
        match = matches.play(experiment.scenario, Candidate(saved["version"], roster), "validation",
                             Trial(seed, opponent), opponents(experiment)[opponent], side)
    session = Recorded.latest
    return match.score, {"replay": json.loads(session.recorder.to_json()), "shots": session.shots,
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
