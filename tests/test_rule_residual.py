"""Rule-initialized policies start at the scripted behavior and can learn away from it."""

import json
import sys
from dataclasses import replace
from math import exp
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from gmcs.actions import Action  # noqa: E402
from gmcs.contact_policy import ContactPursuitPolicy  # noqa: E402
from gmcs.erl.collection import Trial  # noqa: E402
from gmcs.erl.opponents import Stream, derive, fixed_pool, training_pool  # noqa: E402
from gmcs.erl.ppo import Trajectory, update  # noqa: E402
from gmcs.individual.encoding import execution_input  # noqa: E402
from gmcs.individual.experiment import load, restore_head, run  # noqa: E402
from gmcs.individual.matches import references  # noqa: E402
from gmcs.individual.opponents import contact_mix_v2, contact_mix_v3  # noqa: E402
from gmcs.individual.policy import Architecture, Roster, rule_prior  # noqa: E402
from gmcs.individual.training import initial  # noqa: E402
from gmcs.policies import UnitDecisionInput  # noqa: E402
from gmcs.session import GameSession  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "individual_rev11_residual.yaml"
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import evaluate_rule_residual as evaluation  # noqa: E402
finally:
    sys.path.pop(0)


def write_config(tmp_path, **changes):
    data = yaml.safe_load(CONFIG.read_text())
    for key in ("game_config", "unit_config", "training_map"):
        data[key] = str(CONFIG.parent / data[key])
    data["max_steps"] = 2
    data["erl"].update(generations=2, population_size=2, epochs=1,
                       validation_episodes=2, test_episodes=2)
    data.update(changes)
    path = tmp_path / "residual.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.fixture(scope="module")
def experiment():
    return load(CONFIG)


@pytest.fixture(scope="module")
def tank(experiment):
    state = experiment.scenario.initial(42)
    session = GameSession(state, rules_revision=11, seed=42, time_step=0.5, max_steps=2)
    unit = next(u for u in state.units if u.unit_type == "tank")
    return unit.unit_id, UnitDecisionInput(
        session.report_for_unit(unit.unit_id), session.action_mask(unit.unit_id),
    )


def with_target(inputs):
    """Give the tank one legal shot, for which the rule has a single option."""
    from gmcs.observations import Contact, ContactMemory

    own = inputs.report.own_unit
    row, col = own.position
    enemy = Contact(12, 1 - own.team_id, "tank", (row - 1, col), 0, 90)
    report = replace(inputs.report, contacts=(ContactMemory(enemy, inputs.report.tick, True),))
    return UnitDecisionInput(report, replace(inputs.mask, target_ids=(12,), attacks=(True,)))


def probabilities(agent, inputs, rng=0):
    agent.decide(inputs, np.random.default_rng(rng), autonomous=True)
    step = agent.last["execution"]
    features = torch.tensor(step.observation.features)
    logits, value = agent.model.execution(features, torch.tensor(step.observation.mask))
    return logits.detach().softmax(-1), value.detach(), step


def test_untrained_policy_matches_the_rule_plus_exploration(experiment, tank):
    uid, roaming = tank
    for inputs in (roaming, with_target(roaming)):
        choices = ContactPursuitPolicy().options(inputs)
        for seed in (1, 2):
            agent = Roster(experiment.architecture, seed, 42).agent("tank", uid)
            actual, value, step = probabilities(agent, inputs)
            _, actions = execution_input(inputs, 8, 2, goal_free=True)
            legal = sum(step.observation.mask)
            for action, allowed, probability in zip(actions, step.observation.mask, actual):
                expected = 0.05 / legal + 0.95 / len(choices) * (action in choices)
                assert float(probability) == pytest.approx(expected * allowed, abs=1e-6)
            assert float(value) == 0


def test_goal_free_features_and_raw_masks(tank):
    _, inputs = tank
    observation, _ = execution_input(inputs, 8, 2, goal_free=True)
    assert observation.features[-3:] == (0.0, 0.0, 0.0)
    assert observation.mask[1:9] == inputs.mask.moves and any(inputs.mask.moves)
    assert observation.mask[-8:] == inputs.mask.pivots


def test_worked_example_single_legal_shot(tank):
    # Three legal actions, one shot and 5% exploration: 0.95 + 0.05 / 3 on the shot.
    _, inputs = tank
    inputs = with_target(inputs)
    actions = (Action.idle(), Action.move("n"), Action.attack(12), None)
    prior = rule_prior(inputs, actions, (True, True, True, False), 0.05)
    assert [exp(v) for v in prior[:3]] == pytest.approx([1 / 60, 1 / 60, 29 / 30])
    assert prior[3] == 0
    with pytest.raises(ValueError, match="illegal"):
        rule_prior(inputs, actions, (True, True, False, False), 0.05)


def test_ppo_can_replace_the_rule_action(experiment, tank):
    """Reward one rare deviation. Its probability must overtake the scripted shot."""
    uid, inputs = tank
    inputs = with_target(inputs)
    model = Roster(experiment.architecture, 7, 42)
    head = model.types["tank"].execution
    start, _, step = probabilities(model.agent("tank", uid), inputs)
    shot = int(start.argmax())
    for _ in range(40):
        current, value, step = probabilities(model.agent("tank", uid), inputs)
        if current[0] > 0.5:
            break
        batch = tuple(
            replace(step, action=action, value=float(value),
                    log_prob=float(current[action].log().clamp(max=0)), reward=reward)
            for action, reward in ((0, 0.5), (shot, -0.5))
        )
        update(head, "v", [Trajectory("v", head.fingerprint(), "train", (item,))
                           for item in batch],
               learning_rate=0.02, epochs=4, gamma=1.0, clip=0.2)
    learned, _, _ = probabilities(model.agent("tank", uid), inputs)
    assert start[shot] > 0.95 and learned[0] > 0.5 > learned[shot]


def test_generations_resume_and_exported_heads_keep_their_prior(tmp_path):
    torch.set_num_threads(1)
    config = write_config(tmp_path)
    run(config, tmp_path / "a", until=1)
    resumed = run(config, tmp_path / "a", resume=True)
    full = run(config, tmp_path / "b")
    assert [p.model.fingerprint() for p in resumed.population] == [
        p.model.fingerprint() for p in full.population]
    spec = load(config).architecture
    exported = tmp_path / "a" / "tank-execution.pt"
    target = Roster(spec, 1, 2).types["tank"]
    restore_head(exported, target, "execution")
    champion = resumed.population[0].model.types["tank"].execution
    assert target.execution.fingerprint() == champion.fingerprint()
    for other in (replace(spec, rule_exploration=0.1),
                  replace(spec, execution_mode="goal_free", rule_exploration=0.0)):
        with pytest.raises(ValueError, match="Incompatible"):
            restore_head(exported, Roster(other, 1, 2).types["tank"], "execution")


@pytest.mark.parametrize("change", (
    {"rule_exploration": 0.0}, {"rule_exploration": 1.0}, {"rule_exploration": True},
    {"execution_mode": "goal_free"}, {"train_goals": True}, {"version": 4},
))
def test_invalid_residual_profiles_are_rejected(tmp_path, change):
    with pytest.raises(ValueError):
        load(write_config(tmp_path, **change))


def test_exploration_requires_the_residual_mode():
    with pytest.raises(ValueError, match="rule_exploration"):
        Architecture(8, 4, 4, False, execution_mode="goal_free", rule_exploration=0.1)


def test_champion_evaluation_uses_new_paired_fixtures(tmp_path):
    torch.set_num_threads(1)
    path = tmp_path / "run"
    config = write_config(tmp_path)
    run(config, path, seed=43)
    report = evaluation.evaluate(config, path, tmp_path / "result.json",
                                 counts={"pursuit": 2, "random_attack": 1})
    assert report["seed"] == 43 and len(report["untrained"]["scores"]) == 6
    assert report["champion_minus_untrained"]["fixed/pursuit"]["fixtures"] == 2
    seeds = {trial["seed"] for trial in report["trials"]}
    assert len(seeds) == 3
    assert not seeds & {derive(43, stream, g, i) for stream in Stream
                        for g in (0, 2) for i in range(20)}
    with pytest.raises(FileExistsError):
        evaluation.evaluate(config, path, tmp_path / "result.json", counts={"pursuit": 1})


def test_paired_difference_averages_seats_before_uncertainty():
    trials = (Trial(1, "fixed/pursuit"), Trial(2, "fixed/pursuit"))
    result = evaluation.paired_difference([0.2, 0.0, 0.4, 0.2], [0.0, 0.0, 0.0, 0.0], trials)
    row = result["fixed/pursuit"]
    assert row["mean"] == pytest.approx(0.2) and row["standard_error"] == pytest.approx(0.1)


def test_fixture_sets_do_not_share_seeds():
    counts = {"pursuit": 48, "random_attack": 8}
    first, second = (evaluation.fixtures(42, counts, number) for number in (1, 2))
    assert len({trial.seed for trial in (*first, *second)}) == 112
    with pytest.raises(ValueError, match="numbered"):
        evaluation.fixtures(42, {"pursuit": 1}, 0)


def test_single_learner_profile_accumulates_every_ppo_update(tmp_path):
    """Without evolution or competitors, each update starts from the previous one."""
    torch.set_num_threads(1)
    profile = load(ROOT / "configs" / "individual_rev11_residual_ppo.yaml").settings
    assert (profile.evolution, profile.population_size, profile.gradient_candidates) == (
        False, 1, 1)
    erl = yaml.safe_load(write_config(tmp_path).read_text())["erl"]
    config = write_config(tmp_path, erl={**erl, "evolution": False, "population_size": 1})
    run(config, tmp_path / "run")
    reports = [json.loads((tmp_path / "run" / f"generation-{g}.json").read_text())
               for g in (1, 2)]
    assert [r["champion"] for r in reports] == ["ppo-1-0", "ppo-2-0"]
    assert [r["updates"][0]["source"] for r in reports] == ["init-0", "ppo-1-0"]


def test_larger_rollouts_extend_the_same_balanced_mix():
    e = load(ROOT / "configs" / "individual_rev11_residual_ppo16.yaml")
    assert e.settings.rollout_episodes == 16
    state = initial(e.settings, e.architecture)
    pool = training_pool(fixed_pool(references(11)), state.population, (),
                         bind=lambda roster: roster.agent)
    large = contact_mix_v3(e.settings, pool, Stream.ROLLOUT, 3, 16)
    assert large[:4] == contact_mix_v2(e.settings, pool, Stream.ROLLOUT, 3, 4)
    assert len({trial.seed for trial in large}) == 16
    names = [trial.opponent for trial in large]
    assert names.count("fixed/pursuit") == names.count("fixed/random_attack") == 4
    assert names.count("current/init-0") == 8
    assert (contact_mix_v3(e.settings, pool, Stream.FITNESS, 0, 4)
            == contact_mix_v2(e.settings, pool, Stream.FITNESS, 0, 4))
    with pytest.raises(ValueError, match="four trials"):
        contact_mix_v3(e.settings, pool, Stream.ROLLOUT, 3, 6)


@pytest.mark.parametrize("schedule, rollouts", (
    ("contact_mix_v2", 16), ("contact_mix_v3", 6),
))
def test_rollout_budget_must_match_the_schedule(tmp_path, schedule, rollouts):
    erl = yaml.safe_load(write_config(tmp_path).read_text())["erl"]
    config = write_config(tmp_path, opponent_schedule=schedule,
                          erl={**erl, "rollout_episodes": rollouts})
    with pytest.raises(ValueError, match="four"):
        load(config)


def test_larger_rollouts_train_end_to_end(tmp_path):
    torch.set_num_threads(1)
    erl = yaml.safe_load(write_config(tmp_path).read_text())["erl"]
    config = write_config(tmp_path, opponent_schedule="contact_mix_v3", erl={
        **erl, "rollout_episodes": 8, "evolution": False, "population_size": 1})
    run(config, tmp_path / "run")
    report = json.loads((tmp_path / "run" / "generation-2.json").read_text())
    assert report["updates"][0]["episodes"] == 16
    assert report["updates"][0]["source"] == "ppo-1-0"
