"""Trusted collector. Only GameSession invokes policies, with each actor's own view."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
from math import fsum, isclose

import numpy as np

from gmcs.actions import Action, ActionKind
from gmcs.communication import Controller
from gmcs.config import Config
from gmcs.contact_policy import ContactPursuitPolicy
from gmcs.erl.collection import SPLITS, Trial
from gmcs.erl.population import Candidate
from gmcs.erl.ppo import Trajectory
from gmcs.game_rules import PIVOT_REVISIONS, validate_rules_revision
from gmcs.individual.encoding import LEGACY_SCHEMA, PIVOT_SCHEMA
from gmcs.individual.policy import BASES, Agent, Commanded, command, commander
from gmcs.initialization import initialize_game
from gmcs.interactions import InteractionStatus
from gmcs.policies import UnitDecisionInput
from gmcs.reference_policies import random_legal_policies, rule_based_policies, stationary_policies
from gmcs.rewards import ScoreDeltaReward
from gmcs.scoring import EpisodeScoring
from gmcs.session import GameSession
from gmcs.tactical_policy import TacticalPolicy
from gmcs.terrain import TerrainMap
from gmcs.terrain_generation import generate_map
from gmcs.units import Lifecycle, UnitSpec, UnitType


class RandomAttackPolicy:
    """Choose a legal attack first, otherwise choose a legal move uniformly."""

    def decide(self, inputs, rng, *, autonomous):
        if targets := inputs.mask.targets:
            return Action.attack(targets[int(rng.integers(len(targets)))])
        if moves := inputs.mask.directions:
            return Action.move(moves[int(rng.integers(len(moves)))])
        return Action.idle()


def references(rules_revision=9):
    if rules_revision in PIVOT_REVISIONS:
        return {
            "random_attack": lambda kind, uid: RandomAttackPolicy(),
            "pursuit": lambda kind, uid: ContactPursuitPolicy(),
        }
    return {
        "random": lambda kind, uid: random_legal_policies(),
        "rule": lambda kind, uid: rule_based_policies(),
        "stationary": lambda kind, uid: stationary_policies(),
    }


def tactical_references(specs, base_policy="tactical"):
    """The scripted opponents of tactical profiles. Each unit keeps private memory."""
    base = BASES[base_policy]
    return {
        base_policy: lambda kind, uid: base(specs),
        "pursuit": lambda kind, uid: ContactPursuitPolicy(),
        "tactical": lambda kind, uid: TacticalPolicy(specs),
    }


@dataclass(frozen=True)
class Scenario:
    config: Config
    specs: dict[UnitType, UnitSpec]
    composition: dict[UnitType, int]
    max_steps: int
    training_map: TerrainMap | None = None
    rules_revision: int = 9
    # Play matches with the compiled replica of these modules. See gmcs.individual.native.
    native: bool = False

    def __post_init__(self):
        validate_rules_revision(self.rules_revision)
        if self.rules_revision in PIVOT_REVISIONS and self.training_map is None:
            raise ValueError("Revisions 10 and 11 require a fixed map")

    def terrain_for(self, seed: int, split: str):
        """Partition by realized cell layout, since different seeds can generate the same map."""
        buckets = {"train": {0, 1, 2}, "validation": {3}, "test": {4}}[split]
        fixed_digest = (
            sha256(self.training_map.cells.tobytes()).hexdigest()
            if self.training_map is not None else None
        )
        if self.training_map is not None and (
            split == "train" or self.rules_revision in PIVOT_REVISIONS
        ):
            # Trial seeds still drive opponents and dynamics, but never generate this map.
            return self.training_map, None, fixed_digest
        for attempt in range(128):
            map_seed = seed
            if attempt:
                stream = np.random.SeedSequence(seed, spawn_key=(0, attempt))
                map_seed = int(stream.generate_state(1, dtype=np.uint64)[0])
            terrain = generate_map(map_seed, self.config.game.terrain)
            digest = sha256(terrain.cells.tobytes()).hexdigest()
            if digest != fixed_digest and int(digest, 16) % 5 in buckets:
                return terrain, map_seed, digest
        raise ValueError(f"No {split} layout found in 128 attempts. Check terrain diversity")

    def initial(self, seed: int):
        terrain, _, _ = self.terrain_for(seed, "train")
        return initialize_game(terrain, self.specs, self.composition)


@dataclass(frozen=True)
class Match:
    opponent: str
    side: int
    map_seed: int | None
    layout: str
    score: float
    rewards: tuple[float, ...]
    actions: dict[str, int]
    trajectories: dict[tuple[str, str, int], Trajectory]
    metrics: dict | None = None


class ContactMetrics:
    """Count contacts from candidate reports and adjudicated actions."""

    def __init__(self):
        self.active = set()
        self.attacked = set()
        self.hit = set()
        self.totals = Counter()
        self.first_contact = None
        self.first_attack = None
        self.first_hit = None
        self.first_legal_attack = None

    def record(self, reports, event):
        current = set()
        for uid, report in reports.items():
            action = event.actions[uid]
            if action.kind is ActionKind.ATTACK and self.first_attack is None:
                self.first_attack = event.tick
            for memory in report.contacts:
                contact = memory.contact
                if not memory.current or contact.team_id == report.own_unit.team_id:
                    continue
                key = (uid, contact.unit_id)
                current.add(key)
                if self.first_contact is None:
                    self.first_contact = report.tick
                if key not in self.active:
                    self.totals["episodes"] += 1
                if action.kind is ActionKind.ATTACK and action.target_id == contact.unit_id:
                    if key not in self.attacked:
                        self.totals["attacked"] += 1
                        self.attacked.add(key)
                    if event.outcomes[uid] is InteractionStatus.HIT:
                        if self.first_hit is None:
                            self.first_hit = event.tick
                        if key not in self.hit:
                            self.totals["hit"] += 1
                            self.hit.add(key)
        self.active = current
        self.attacked.intersection_update(current)
        self.hit.intersection_update(current)

    def summary(self):
        return {
            "first_contact_tick": self.first_contact, "first_attack_tick": self.first_attack,
            "first_hit_tick": self.first_hit, "contact_episodes": self.totals["episodes"],
            "first_legal_attack_tick": self.first_legal_attack,
            "episodes_with_attack": self.totals["attacked"],
            "episodes_with_hit": self.totals["hit"],
            "contact_attack_conversion": (self.totals["attacked"] / self.totals["episodes"]
                                          if self.totals["episodes"] else None),
            "contact_hit_conversion": (self.totals["hit"] / self.totals["episodes"]
                                       if self.totals["episodes"] else None),
        }


def play(
    scenario: Scenario, candidate: Candidate, split: str, trial: Trial, opponent, side: int,
    *, training: bool = False,
) -> Match:
    if split not in SPLITS or (training and split != "train"):
        raise ValueError("Only training matches can produce experience")
    uses_pivots = scenario.rules_revision in PIVOT_REVISIONS
    schema = PIVOT_SCHEMA if uses_pivots else LEGACY_SCHEMA
    if candidate.model.policy_schema != schema:
        raise ValueError("Policy schema is incompatible with the game revision")
    terrain, map_seed, layout = scenario.terrain_for(trial.seed, split)
    state = initialize_game(terrain, scenario.specs, scenario.composition)
    scoring = EpisodeScoring.from_initial_state(state)
    initial_score = scoring.scores(state)[side]
    reward = ScoreDeltaReward(scoring)
    agents: dict[int, Agent | Commanded] = {}
    policies, streams = {}, {}
    samples = defaultdict(list)
    lived = Counter()
    fingerprints = {}
    counts = Counter()
    metrics = ContactMetrics() if uses_pivots else None
    rewards = []
    slots = Counter()
    for unit in state.units:
        uid, kind = unit.unit_id, unit.unit_type.value
        own = unit.team_id == side
        if own:
            agents[uid] = candidate.model.agent(kind, uid)
            policies[uid] = agents[uid]
        else:
            policies[uid] = opponent(kind, uid)
        slot = slots[unit.team_id]
        slots[unit.team_id] += 1
        seed = np.random.SeedSequence(trial.seed, spawn_key=(1 if own else 2, slot))
        streams[uid] = np.random.Generator(np.random.PCG64(seed))
    hives = {}
    for team in (0, 1):
        units = [policies[unit.unit_id] for unit in state.units if unit.team_id == team]
        if any(isinstance(unit, Commanded) and unit.pooled for unit in units):
            hives[team] = commander(units), units
    session = GameSession(
        state, seed=trial.seed, time_step=scenario.config.game.time_step,
        max_steps=scenario.max_steps, rules_revision=scenario.rules_revision,
        controllers=[Controller(team, team) for team in hives],
        assignments={unit.unit_id: unit.team_id for unit in state.units if unit.team_id in hives},
    )

    def lead(team, units, leader):
        """Give a hive the reports and masks of its own team only."""
        def decide(report, _):
            active = [r for r in report.unit_reports if r.own_unit.lifecycle == "active"]
            fallen = tuple(r for r in report.unit_reports if r.own_unit.lifecycle != "active")
            views = {r.own_unit.unit_id: UnitDecisionInput(
                r, session.action_mask(r.own_unit.unit_id)) for r in active}
            return command(leader, units, views, fallen, streams)

        return session.decide_controller(team, decide, streams[units[0].unit_id])

    if training:
        for kind, model in candidate.model.types.items():
            for name, head in model.named_children():
                if next(head.parameters()).requires_grad:
                    fingerprints[kind, name] = head.fingerprint()

    while session.outcome is None:
        actions = {}
        for team, (leader, units) in hives.items():
            actions.update(lead(team, units, leader))
        reports = {}
        for unit in state.units:
            if unit.lifecycle != Lifecycle.ACTIVE:
                continue
            uid = unit.unit_id
            if unit.team_id not in hives:
                actions[uid] = session.decide_unit_action(
                    uid, {unit.unit_type: policies[uid]}, streams[uid],
                )
            if uid in agents:
                counts[actions[uid].kind.value] += 1
                if metrics is not None:
                    reports[uid] = session.report_for_unit(uid)
                    if metrics.first_legal_attack is None and session.action_mask(uid).targets:
                        metrics.first_legal_attack = reports[uid].tick
        result = session.step(actions)
        successor = result.state
        if metrics is not None:
            metrics.record(reports, result.event)
        delta = reward(state, actions, successor)[side]
        rewards.append(delta)
        if training:
            for uid, agent in agents.items():
                if uid in actions:
                    lived[uid] += 1
                    for key in samples:
                        # A choice still in progress collects the rewards of each tick.
                        if key[2] == uid and key[1] not in agent.last:
                            last = samples[key][-1]
                            samples[key][-1] = replace(last, reward=last.reward + delta)
                    for name, step in agent.last.items():
                        kind = agent.model.kind
                        if (kind, name) in fingerprints:
                            samples[kind, name, uid].append(replace(step, reward=delta))
        state = successor

    score = scoring.scores(state)[side]
    if not isclose(fsum(rewards), score - initial_score, abs_tol=1e-12):
        raise RuntimeError("Score and accumulated team reward disagree")
    trajectories = {}
    for (kind, name, uid), steps in samples.items():
        trajectories[kind, name, uid] = Trajectory(
            f"{candidate.version}/{kind}/{name}", fingerprints[kind, name], split,
            tuple(steps), tuple(rewards[lived[uid]:]),
        )
    return Match(
        trial.opponent, side, map_seed, layout, score, tuple(rewards), dict(counts), trajectories,
        metrics.summary() if metrics is not None else None,
    )


def collect(scenario, candidate, split, trials, pool, workers, *, training=False):
    """Run both sides of each fixture. One environment and one agent set per match."""
    if scenario.native:
        from gmcs.individual.native import collect as native_collect
        return native_collect(scenario, candidate, split, trials, pool, workers, training=training)

    def run(job):
        trial, side = job
        return play(
            scenario, candidate, split, trial, pool[trial.opponent], side, training=training,
        )

    jobs = [(trial, side) for trial in trials for side in (0, 1)]
    if workers == 1:
        return tuple(map(run, jobs))
    with ThreadPoolExecutor(max_workers=min(len(jobs), workers)) as executor:
        return tuple(executor.map(run, jobs))
