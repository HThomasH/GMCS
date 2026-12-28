"""PPO over short maneuvers, starting from the unchanged tactical policy."""

import importlib.util
import json
from dataclasses import replace
from math import fsum
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from test_tactical_policy import contact, observation  # noqa: E402

from gmcs.actions import Action, ActionKind, Direction  # noqa: E402
from gmcs.erl.collection import Trial  # noqa: E402
from gmcs.erl.opponents import Stream, training_pool  # noqa: E402
from gmcs.individual.experiment import load, opponents, run  # noqa: E402
from gmcs.individual.maneuvers import MANEUVERS, available, maneuver_action  # noqa: E402
from gmcs.individual.matches import collect  # noqa: E402
from gmcs.individual.opponents import tactical_mix_v1  # noqa: E402
from gmcs.individual.policy import Roster  # noqa: E402
from gmcs.individual.training import initial  # noqa: E402
from gmcs.policies import UnitDecisionInput  # noqa: E402
from gmcs.session import GameSession  # noqa: E402
from gmcs.tactical_policy import TacticalPolicy  # noqa: E402

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "individual_rev11_tactical_ppo.yaml"
SPEC = importlib.util.spec_from_file_location(
    "evaluate_rule_residual", CONFIG.parents[1] / "scripts" / "evaluate_rule_residual.py")
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


@pytest.fixture(scope="module")
def experiment():
    return load(CONFIG)


def ally(position):
    memory = contact(position, uid=1)
    return replace(memory, contact=replace(memory.contact, team_id=0))


def write_config(tmp_path, **changes):
    data = yaml.safe_load(CONFIG.read_text())
    for key in ("game_config", "unit_config", "training_map"):
        data[key] = str(CONFIG.parent / data[key])
    data["max_steps"] = 3
    data["erl"].update(generations=2, rollout_episodes=4, epochs=1)
    data.update(changes)
    path = tmp_path / "maneuvers.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def biased(experiment, name, **changes):
    """Build a roster that always picks one maneuver when it is available."""
    spec = replace(experiment.architecture, **changes)
    roster = Roster(spec, 1, 2, experiment.scenario.specs)
    with torch.no_grad():
        for model in roster.types.values():
            model.execution.actor.bias[MANEUVERS.index(name)] = 50.0
    return roster


def test_following_reproduces_the_tactical_policy(experiment):
    state = experiment.scenario.initial(5)
    session = GameSession(state, rules_revision=11, seed=5, time_step=0.5, max_steps=12)
    roster = biased(experiment, "follow")
    agents = {u.unit_id: roster.agent(u.unit_type.value, u.unit_id) for u in state.units}
    rules = {u.unit_id: TacticalPolicy(experiment.scenario.specs) for u in state.units}
    while session.outcome is None:
        actions = {}
        for uid in agents:
            inputs = UnitDecisionInput(session.report_for_unit(uid), session.action_mask(uid))
            stream, control = (np.random.default_rng([session.tick, uid]) for _ in range(2))
            actions[uid] = agents[uid].decide(inputs, stream, autonomous=True)
            if agents[uid].last:
                control.random()  # The maneuver choice uses one draw.
            assert actions[uid] == rules[uid].decide(inputs, control, autonomous=True)
        session.step(actions)


def test_initial_network_mostly_follows(experiment):
    head = Roster(experiment.architecture, 1, 2, experiment.scenario.specs).types["tank"].execution
    assert head.actor.out_features == len(MANEUVERS)
    assert not head.actor.weight.any() and not head.critic.weight.any()


def test_a_maneuver_lasts_until_its_end_or_a_new_enemy(experiment):
    agent = biased(experiment, "wait").agent("tank", 0)
    sampled = []
    for tick in range(20, 30):
        # An enemy appears on tick 23, before the first choice expires.
        memories = (contact((6, 1), tick=tick),) if tick >= 23 else ()
        action = agent.decide(observation(*memories, tick=tick), np.random.default_rng(tick),
                              autonomous=True)
        assert action == Action.idle()
        sampled.append(bool(agent.last))
    assert [i for i, new in enumerate(sampled) if new] == [0, 3]


def test_maneuvers_never_replace_a_shot(experiment):
    agent = biased(experiment, "retreat").agent("tank", 0)
    inputs = observation(contact((6, 4)), targets=(10,))
    assert agent.decide(inputs, np.random.default_rng(1), autonomous=True) == Action.attack(10)


def test_maneuver_steps_and_availability():
    # Worked example: the tank is at (6, 6), its ally at (6, 9) and an enemy at (6, 2).
    inputs = observation(ally((6, 9)), contact((6, 2)))
    assert all(available(inputs))
    assert maneuver_action("regroup", inputs) == Action.move(Direction.E)
    assert maneuver_action("approach", inputs) == Action.move(Direction.W)
    assert maneuver_action("retreat", inputs).direction in (
        Direction.NE, Direction.E, Direction.SE)
    assert maneuver_action("advance", inputs).kind is ActionKind.MOVE
    assert maneuver_action("wait", inputs) == Action.idle()
    assert maneuver_action("regroup", observation(ally((6, 9)), moves=())) == Action.idle()
    assert available(observation()) == (True, True, True, False, False, False)
    with pytest.raises(ValueError, match="Unknown"):
        maneuver_action("dance", inputs)


def test_choices_collect_every_reward_until_the_next_one(experiment):
    candidate = initial(experiment.settings, experiment.architecture,
                        experiment.scenario.specs).population[0]
    matches = collect(experiment.scenario, candidate, "train", [Trial(7, "fixed/tactical")],
                      opponents(experiment), 1, training=True)
    assert any(match.score for match in matches)
    for match in matches:
        for trajectory in match.trajectories.values():
            assert len(trajectory.steps) < len(match.rewards)
            total = fsum((*(step.reward for step in trajectory.steps), *trajectory.tail_rewards))
            assert total == pytest.approx(match.score)


def test_tactical_mix_and_opponents(experiment):
    fixed = opponents(experiment)
    assert set(fixed) == {"fixed/pursuit", "fixed/tactical"}
    assert fixed["fixed/tactical"]("tank", 0) is not fixed["fixed/tactical"]("tank", 1)
    settings = experiment.settings
    population = initial(settings, experiment.architecture, experiment.scenario.specs).population
    pool = training_pool(fixed, population, (), bind=lambda roster: roster.agent)
    names = [t.opponent for t in tactical_mix_v1(settings, pool, Stream.ROLLOUT, 1, 8)]
    assert names.count("fixed/tactical") == 4 and names.count("current/init-0") == 4


def test_generations_resume_identically(tmp_path):
    torch.set_num_threads(1)
    config = write_config(tmp_path)
    run(config, tmp_path / "a", until=1)
    resumed = run(config, tmp_path / "a", resume=True)
    full = run(config, tmp_path / "b")
    assert [p.model.fingerprint() for p in resumed.population] == [
        p.model.fingerprint() for p in full.population]
    report = evaluation.evaluate(config, tmp_path / "a", tmp_path / "result.json",
                                 counts={"tactical": 2, "pursuit": 1}, checkpoints=(1,))
    assert report["checkpoints"]["1"]["version"] == "ppo-1-0"
    assert set(report["champion_minus_checkpoints"]["1"]) == {"fixed/tactical", "fixed/pursuit"}
    with pytest.raises(ValueError, match="Checkpoints"):
        evaluation.evaluate(config, tmp_path / "a", tmp_path / "other.json",
                            counts={"tactical": 1}, checkpoints=(2,))
    assert report["champion"]["version"] == "ppo-2-0"
    assert set(report["champion"]["by_seat"]) == {"fixed/tactical", "fixed/pursuit"}
    protocol = json.loads((tmp_path / "a" / "manifest.json").read_text())["protocol"]
    assert protocol["architecture"]["maneuver_ticks"] == 8


@pytest.mark.parametrize("change", (
    {"maneuver_ticks": 0}, {"maneuver_ticks": True}, {"rule_exploration": 0}, {"version": 5},
    {"opponent_schedule": "contact_mix_v3"}, {"execution_mode": "rule_residual"},
))
def test_invalid_profiles_are_rejected(tmp_path, change):
    with pytest.raises(ValueError):
        load(write_config(tmp_path, **change))


def test_long_profile_only_changes_the_number_of_generations():
    short, long = load(CONFIG), load(CONFIG.with_stem(f"{CONFIG.stem}_long"))
    assert long.settings.generations == 160
    assert replace(long.settings, generations=24) == short.settings
    assert long.architecture == short.architecture and (
        long.opponent_schedule == short.opponent_schedule)


def test_roster_requires_the_public_catalog(experiment):
    with pytest.raises(ValueError, match="catalog"):
        Roster(experiment.architecture, 1, 2)
