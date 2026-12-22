"""Pair a frozen imitation-only roster with its scripted pursuit teacher."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import dist, isclose
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from rev11_imitation_prepare import CONFIG, ROOT

from gmcs.actions import ActionKind, Direction
from gmcs.engine import PivotStatus
from gmcs.erl.collection import Trial
from gmcs.erl.opponents import Stream, derive, fixed_pool
from gmcs.individual import matches
from gmcs.individual.encoding import execution_input
from gmcs.individual.experiment import _metadata, _settings, load, warm_population
from gmcs.interactions import InteractionStatus
from gmcs.movement import MoveStatus
from gmcs.policies import UnitDecisionInput
from gmcs.replay import ReplayRecorder, parse_replay
from gmcs.session import GameSession
from gmcs.visualization import render_replay

PAIR_COUNT = 4
VALIDATION_NAMESPACE = 1
OPPONENT = "fixed/pursuit"
HEADINGS = dict(zip(Direction, range(0, 360, 45), strict=True))


class TeamTrace:
    def __init__(self):
        self.contacts = matches.ContactMetrics()
        self.tally = Counter()
        self.by_type = defaultdict(Counter)
        self.ready_observations = defaultdict(list)
        self.first_ready = None

    def record(self, decisions, event, state):
        self.contacts.record({uid: row[0] for uid, row in decisions.items()}, event)
        first_ready = None
        for uid, (report, mask, action) in decisions.items():
            own, kind = report.own_unit, report.own_unit.unit_type
            action_kind = action.kind.value
            self.tally["decisions"] += 1
            self.tally[action_kind] += 1
            self.by_type[kind][action_kind] += 1
            if mask.targets:
                observation, _ = execution_input(UnitDecisionInput(report, mask), 8, 2,
                                                 goal_free=True)
                self.ready_observations[kind].append(observation)
                self.tally["legal_attack_decisions"] += 1
                first_ready = first_ready or {"tick": event.tick, "ready_units": [], "attacked": []}
                first_ready["ready_units"].append(uid)
                if action.kind is ActionKind.ATTACK:
                    self.tally["attacked_while_legal"] += 1
                    first_ready["attacked"].append(uid)
            if action.kind is ActionKind.PIVOT:
                cue = report.incoming_fire_direction
                if cue is not None:
                    self.tally["pivot_with_cue"] += 1
                    if cue == action.direction:
                        self.tally["pivot_toward_cue"] += 1
                if HEADINGS[action.direction] == own.orientation:
                    self.tally["same_heading_pivot"] += 1
            if event.outcomes[uid] is InteractionStatus.HIT:
                self.tally["hits"] += 1
            enemies = [m.contact.position for m in report.contacts
                       if m.current and m.contact.team_id != own.team_id]
            if enemies and all(dist(own.position, cell) > report.own_spec.interaction_range
                               for cell in enemies):
                self.tally["visible_outside_range"] += 1
                if event.outcomes[uid] is MoveStatus.MOVED:
                    self.tally["moves_when_outside_range"] += 1
                    end = state.get_unit(uid).position
                    if min(dist(end, cell) for cell in enemies) < min(
                        dist(own.position, cell) for cell in enemies
                    ):
                        self.tally["closing_moves_when_outside_range"] += 1
        if self.first_ready is None and first_ready is not None:
            self.first_ready = first_ready
            self.contacts.first_legal_attack = first_ready["tick"] - 1

    @torch.no_grad()
    def summary(self, roster):
        attack_probability_sum = 0.0
        attack_argmax = 0
        for kind, observations in self.ready_observations.items():
            head = roster.types[kind].execution
            features = torch.tensor([obs.features for obs in observations])
            masks = torch.tensor([obs.mask for obs in observations])
            logits, _ = head(features, masks)
            end = 9 + roster.types[kind].capacity
            attack_probability_sum += float(logits.softmax(dim=-1)[:, 9:end].sum())
            modes = logits.argmax(dim=-1)
            attack_argmax += int(((modes >= 9) & (modes < end)).sum())
        return {
            **self.contacts.summary(),
            "first_ready": self.first_ready, "counts": self.tally, "by_type": self.by_type,
            "student_on_legal_attack_observations": {
                "count": self.tally["legal_attack_decisions"],
                "attack_probability_sum": attack_probability_sum, "attack_argmax": attack_argmax,
            },
        }


def play(scenario, student, trial, side, teacher, replay_path=None):
    class ObservedSession(GameSession):
        def __init__(self, initial, **kwargs):
            super().__init__(initial, **kwargs)
            self.roles = (TeamTrace(), TeamTrace())
            self.decisions = {}
            self.masks = {}
            self.destroyed = []
            self.observers = tuple(unit.unit_id for unit in initial.units)
            self.recorder = None
            if replay_path:
                self.recorder = ReplayRecorder(initial, observers=self.observers,
                                               rules_revision=self.rules_revision)
                self.capture(initial)

        def capture(self, state, pivots=()):
            self.recorder.capture(
                state, tick=self.tick, outcome=self.outcome, pivoted_unit_ids=pivots,
                reports=(self.report_for_unit(uid) for uid in self.observers),
            )

        def action_mask(self, uid):
            if uid not in self.masks:
                self.masks[uid] = super().action_mask(uid)
            return self.masks[uid]

        def decide_unit_action(self, uid, policies, rng):
            action = super().decide_unit_action(uid, policies, rng)
            self.decisions[uid] = self.report_for_unit(uid), self.masks[uid], action
            return action

        def step(self, actions):
            result = super().step(actions)
            event = result.event
            for team, trace in enumerate(self.roles):
                trace.record({uid: row for uid, row in self.decisions.items()
                              if row[0].own_unit.team_id == team}, event, result.state)
            self.decisions.clear()
            self.masks.clear()
            if event.destroyed_unit_ids:
                self.destroyed.append([event.tick, list(event.destroyed_unit_ids)])
            if self.recorder:
                pivots = (uid for uid, status in event.outcomes.items()
                          if status is PivotStatus.PIVOTED)
                self.capture(result.state, pivots)
            return result

    sessions = []

    def session_factory(*args, **kwargs):
        session = ObservedSession(*args, **kwargs)
        sessions.append(session)
        return session

    started = perf_counter()
    with patch.object(matches, "GameSession", session_factory):
        match = matches.play(scenario, student, "validation", trial, teacher, side)
    elapsed = perf_counter() - started
    session = sessions[0]
    student_metrics, teacher_metrics = (
        session.roles[i].summary(student.model) for i in (side, 1 - side)
    )
    assert student_metrics["counts"]["decisions"] == sum(match.actions.values())
    assert all(student_metrics[key] == value for key, value in match.metrics.items())
    assert all(role["by_type"]["drone"]["pivot"] == 0
               for role in (student_metrics, teacher_metrics))
    if session.recorder:
        recording = session.recorder.to_json()
        frames = parse_replay(recording)["frames"]
        assert len(frames) == len(match.rewards) + 1 and frames[-1]["outcome"] is not None
        assert isclose(frames[-1]["scores"][str(side)], match.score)
        replay_path.write_text(render_replay(recording), encoding="utf-8")
    return {
        "seed": str(trial.seed), "student_side": side, "score": match.score,
        "ticks": len(match.rewards), "seconds": elapsed, "winner": session.outcome.winning_team_id,
        "end_reason": session.outcome.reason, "destroyed_by_tick": session.destroyed,
        "student": student_metrics, "teacher": teacher_metrics,
        "replay": replay_path.name if replay_path else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(42, 43, 44))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--replay-pair", type=int, choices=range(1, PAIR_COUNT + 1))
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = args.output / f"seed-{args.seed}"
    experiment = load(args.config)
    settings = _settings(experiment, None, args.seed)
    checkpoint = args.checkpoint or output / "warm" / "post-imitation.pt"
    student = warm_population(experiment, settings, checkpoint).population[0]
    fingerprint = student.model.fingerprint()
    teacher = fixed_pool(matches.references(experiment.scenario.rules_revision))[OPPONENT]
    trials = [
        Trial(derive(args.seed, Stream.VALIDATION, VALIDATION_NAMESPACE, index), OPPONENT)
        for index in range(1, PAIR_COUNT + 1)
    ]
    replay_pair = args.replay_pair if args.replay_pair else (1 if args.seed == 42 else None)
    output.mkdir(parents=True, exist_ok=True)
    games = []
    for pair, trial in enumerate(trials, 1):
        if args.replay_pair and pair != args.replay_pair:
            continue
        for side in (0, 1):
            path = output / f"pair-{pair}-student-side-{side}.html" if pair == replay_pair else None
            row = play(experiment.scenario, student, trial, side, teacher, path)
            games.append(row)
            print(f"Seed {args.seed} pair {pair} side {side}: {row['score']:+.3f}, "
                  f"{row['ticks']} ticks, {row['seconds']:.1f} s", flush=True)
    assert student.model.fingerprint() == fingerprint
    protocol = {
        "experiment": _metadata(experiment), "root_seed": args.seed, "split": "validation",
        "validation_namespace": VALIDATION_NAMESPACE, "student_slot": 0,
        "student_version": student.version, "student_fingerprint": fingerprint,
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "optimizer_steps": 0, "ppo_trajectories": 0, "opponent": OPPONENT,
    }
    report = {"protocol": protocol, "games": games}
    filename = f"replay-pair-{replay_pair}.json" if args.replay_pair else "evaluation.json"
    (output / filename).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
