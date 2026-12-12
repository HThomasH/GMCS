"""Stage 12 conformance checks on the real session and ERL generation loop."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from gmcs.actions import ActionKind  # noqa: E402
from gmcs.communication import Controller, Instruction  # noqa: E402
from gmcs.erl.collection import Trial  # noqa: E402
from gmcs.erl.evolution import breed  # noqa: E402
from gmcs.erl.opponents import fixed_pool  # noqa: E402
from gmcs.goals import Goal  # noqa: E402
from gmcs.individual.encoding import encode, execution_input  # noqa: E402
from gmcs.individual.experiment import load, restore_head, run  # noqa: E402
from gmcs.individual.matches import collect, play, references  # noqa: E402
from gmcs.individual.policy import Roster  # noqa: E402
from gmcs.individual.training import initial, learn  # noqa: E402
from gmcs.observations import Contact, ContactMemory  # noqa: E402
from gmcs.policies import UnitDecisionInput  # noqa: E402
from gmcs.session import GameSession  # noqa: E402
from gmcs.units import UnitType  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "individual.yaml"


@pytest.fixture
def case():
    e = load(CONFIG)
    return e, initial(e.settings, e.architecture).population[0]


def session(state, **kwargs):
    return GameSession(state, seed=2, time_step=0.5, max_steps=10, **kwargs)


def view(game, uid):
    return UnitDecisionInput(game.report_for_unit(uid), game.action_mask(uid))


def test_same_type_shares_only_parameters_and_reset_discards_memory(case):
    e, candidate = case
    game = session(e.scenario.initial(44))
    first, second = [candidate.model.agent("tank", i) for i in (0, 1)]
    assert first.model is second.model
    assert first.model is not candidate.model.types["ship"]
    assert first.last is not second.last
    start = view(game, 0)
    for i, agent in enumerate((first, second)):
        action = game.decide_unit_action(i, {UnitType.TANK: agent}, np.random.default_rng(i))
        assert game.action_mask(i).allows(action)
        assert set(agent.last) == {"goal", "execution"}
    assert first.last["goal"].observation != second.last["goal"].observation
    with pytest.raises(ValueError, match="another unit"):
        first.decide(view(game, 1), np.random.default_rng(42), autonomous=True)
    game.step()
    assert game.tick == 1
    game.reset()
    assert view(game, 0) == start
    assert candidate.model.agent("tank", 0).last == {}


def test_downlink_bypasses_selector_and_suppresses_moves_at_goal(case, monkeypatch):
    e, candidate = case
    game = session(e.scenario.initial(44), controllers=(Controller(10, 0),), assignments={0: 10})
    agent = candidate.model.agent("tank", 0)
    monkeypatch.setattr(agent, "select_goal", lambda *_: pytest.fail("Selector called"))
    y, x = game.report_for_unit(0).own_unit.position
    for goal in (Goal.hold(), Goal.goto(x, y), Goal.goto(7, 7)):
        game.set_instruction(10, 0, Instruction(goal))
        action = game.decide_unit_action(0, {UnitType.TANK: agent}, np.random.default_rng(3))
        assert set(agent.last) == {"execution"}
        obs = agent.last["execution"].observation
        assert obs.features[-3] == float(goal.destination is not None)
        if goal.destination in (None, (y, x)):
            assert not any(obs.mask[1:9])
            assert action.kind != ActionKind.MOVE
        else:
            assert obs.mask[1:9] == game.action_mask(0).moves
            assert obs.features[-2:] == ((7-y)/10, (7-x)/10)


def test_hidden_enemy_health_does_not_change_policy_input_or_decision(case):
    e, candidate = case
    state = e.scenario.initial(44)
    before = view(session(state), 0)
    seen = {m.contact.unit_id for m in before.report.contacts}
    hidden = next(u for u in state.units if u.team_id == 1 and u.unit_id not in seen)
    hidden.health /= 2
    after = view(session(state), 0)
    assert before == after
    agents = [candidate.model.agent("tank", 0) for _ in range(2)]
    decisions = [
        agent.decide(inputs, np.random.default_rng(1), autonomous=True)
        for agent, inputs in zip(agents, (before, after), strict=True)
    ]
    assert decisions[0] == decisions[1]
    assert agents[0].last == agents[1].last
    assert set(vars(agents[0])) == {"unit_id", "model", "last"}


def test_unknown_historical_and_legal_target_slots_are_distinct(case):
    e, _ = case
    decision = view(session(e.scenario.initial(44)), 0)
    contact = Contact(7, 1, "ship", (7, 7), 90, 50)
    report = replace(decision.report, tick=4, contacts=(), goal=Goal.goto(1, 1))
    mask = replace(decision.mask, target_ids=(7,), attacks=(True,))
    unknown = UnitDecisionInput(report, mask)
    assert encode(unknown, 1)[-10:] == (0.0,) * 10
    for current in (False, True):
        memory = ContactMemory(contact, 4 if current else 1, current)
        inputs = replace(unknown, report=replace(report, contacts=(memory,)))
        obs, options = execution_input(inputs, 1)
        assert obs.features[-13:-11] == (1, float(current))
        assert obs.mask[-1] is current
        assert (options[-1] is not None) is current


def test_fresh_agent_trajectories_and_team_rewards(case):
    e, candidate = case
    match = play(
        e.scenario, candidate, "train", Trial(44, "rule"), references()["rule"], 0,
        training=True,
    )
    assert len(match.trajectories) == 8
    assert sum(match.rewards) == pytest.approx(match.score)
    assert any(t.tail_rewards for t in match.trajectories.values())
    for (kind, name, _), trajectory in match.trajectories.items():
        assert trajectory.version == f"{candidate.version}/{kind}/{name}"
        assert tuple(s.reward for s in trajectory.steps) + trajectory.tail_rewards == match.rewards
        assert all(s.observation.mask[s.action] for s in trajectory.steps)
    with pytest.raises(ValueError, match="training"):
        play(e.scenario, candidate, "test", Trial(44, "rule"), references()["rule"], 0,
             training=True)


def test_parallel_self_play_uses_fresh_sessions_and_paired_seats(case):
    e, candidate = case
    args = (replace(e.scenario, max_steps=3), candidate, "train", [Trial(42, "self")],
            {"self": candidate.model.agent})
    serial = collect(*args, 1, training=True)
    assert [m.side for m in serial] == [0, 1]
    assert serial == collect(*args, 2, training=True)


def test_realized_terrain_is_disjoint_even_when_trial_seeds_repeat(case):
    e, _ = case
    seen = set()
    for split in ("train", "validation", "test"):
        layouts = {e.scenario.terrain_for(seed, split)[2] for seed in range(12)}
        assert not layouts & seen
        seen.update(layouts)


def test_gradients_reach_each_type_and_each_head(case):
    e, source = case
    original = source.model.fingerprint()
    trial = Trial(44, "fixed/rule")
    learned, report = learn(
        e.settings, e.scenario, source, "updated", (trial,), fixed_pool(references()),
    )
    assert source.model.fingerprint() == original
    assert report["optimizer_steps"] == 12
    for kind in ("tank", "ship", "drone"):
        for name in ("goal", "execution"):
            before = getattr(source.model.types[kind], name)
            after = getattr(learned.model.types[kind], name)
            assert not torch.equal(before.actor.weight, after.actor.weight)
            assert report["losses"][f"{kind}/{name}"]["trajectories"] == (
                4 if kind == "tank" else 2
            )


def test_ablation_freezes_components_during_gradient_and_mutation(case):
    e, _ = case
    spec = replace(e.architecture, train_goals=False, train_types=("tank",))
    pop = initial(e.settings, spec).population
    offspring = breed(pop, generation=2, elite_count=1, mutation_rate=1, mutation_std=0.1, seed=3)
    learned, report = learn(
        e.settings, e.scenario, offspring[1], "new", [Trial(44, "fixed/rule")],
        fixed_pool(references()),
    )
    assert list(report["losses"]) == ["tank/execution"]
    for name, value in pop[0].model.named_parameters():
        if not name.startswith("types.tank.execution"):
            assert torch.equal(value, learned.model.get_parameter(name))


def test_resume_and_component_round_trip(tmp_path):
    data = yaml.safe_load(CONFIG.read_text())
    for key in ("game_config", "unit_config"):
        data[key] = str(CONFIG.parent / data[key])
    data["max_steps"] = 3
    data["erl"].update(
        generations=2, rollout_episodes=1, fitness_episodes=1, validation_episodes=1,
        test_episodes=1, population_size=2, epochs=1,
    )
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump(data))
    output = tmp_path / "paused"
    run(config, output, until=1)
    assert "test" not in json.loads((output / "generation-1.json").read_text())
    actual = run(config, output, resume=True)
    expected = run(config, tmp_path / "full")
    assert [p.model.fingerprint() for p in actual.population] == [
        p.model.fingerprint() for p in expected.population
    ]
    roster = Roster(load(config).architecture, 1337, 7)
    for kind, model in roster.types.items():
        for name in ("goal", "execution"):
            restore_head(output / f"{kind}-{name}.pt", model, name)
    assert roster.fingerprint() == actual.population[0].model.fingerprint()
    with pytest.raises(ValueError, match="Incompatible"):
        restore_head(output / "tank-goal.pt", roster.types["ship"], "goal")
