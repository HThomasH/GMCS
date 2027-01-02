"""Profiles, opponents, training and evaluation of learned teams."""

import importlib.util
import json
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from math import fsum
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from gmcs.erl.collection import Trial  # noqa: E402
from gmcs.erl.opponents import Stream, derive, training_pool  # noqa: E402
from gmcs.erl.ppo import update  # noqa: E402
from gmcs.individual.__main__ import main  # noqa: E402
from gmcs.individual.experiment import (  # noqa: E402
    evaluate_only,
    load,
    opponents,
    restore_head,
    run,
    trained_opponent,
)
from gmcs.individual.learning import fit, returns  # noqa: E402
from gmcs.individual.matches import collect  # noqa: E402
from gmcs.individual.opponents import (  # noqa: E402
    best_opponents_v1,
    best_rules_v1,
    tactical_mix_v1,
    varied_mix_v2,
    varied_mix_v3,
)
from gmcs.individual.policy import Roster  # noqa: E402
from gmcs.individual.training import initial  # noqa: E402
from gmcs.simulator import FIXED, MANEUVERS, Game, gradient  # noqa: E402
from gmcs.units import UnitType  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TACTICAL = CONFIGS / "individual_rev11_tactical_ppo.yaml"


def script(name):
    spec = importlib.util.spec_from_file_location(name, CONFIGS.parent / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluation, comparison = script("evaluate_rule_residual"), script("compare_systems")
torch.set_num_threads(1)


def write_config(path, source=TACTICAL, **changes):
    """Copy a profile with a tiny budget and some changed fields."""
    data = yaml.safe_load(source.read_text())
    for key in ("game_config", "unit_config", "training_map"):
        data[key] = str(CONFIGS / data[key])
    data["max_steps"] = 3
    data["erl"].update(generations=1, rollout_episodes=4, epochs=1, hidden=8)
    data["erl"].update(changes.pop("erl", {}))
    data.update(changes)
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.fixture(scope="module")
def experiment():
    return load(TACTICAL)


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    """Train two tiny networks to serve as frozen opponents."""
    folder = tmp_path_factory.mktemp("frozen")
    config = write_config(folder / "source.yaml")
    for seed in (1, 2):
        run(config, folder / str(seed), seed=seed)
    return [folder / str(seed) / "generation-1.pt" for seed in (1, 2)]


def entry(path):
    return {"checkpoint": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def varied(folder, frozen, name="varied.yaml", **changes):
    return write_config(folder / name, **{
        "version": 8, "opponent_schedule": "varied_mix_v2", "base_policy": "squad",
        "simulator": "native", "trained_opponents": {"past": entry(frozen[0])}, **changes,
        "erl": {"rollout_episodes": 8, **changes.get("erl", {})},
    })


def commanded(folder, frozen, command, **changes):
    return write_config(folder / f"{command}.yaml", CONFIGS / "pilot8_centralized.yaml", **{
        "command": command, "trained_opponents": {"past": entry(frozen[0])}, **changes,
        "erl": {"rollout_episodes": 8, **changes.get("erl", {})},
    })


def randomize(roster, seed=0, scale=0.5):
    """Random output weights make a network use all its choices."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for model in roster.types.values():
            head = model.execution
            for layer in ((head.actor, head.critic) if hasattr(head, "actor") else
                          (head.orders, head.query, head.critic)):
                layer.weight.copy_(scale * torch.randn(layer.weight.shape, generator=generator))


def test_an_untrained_network_follows_its_rule_except_for_exploration(experiment):
    head = Roster(experiment.architecture, 1, 2).types["tank"].execution
    assert head.actor.out_features == len(MANEUVERS)
    assert not head.actor.weight.any() and not head.critic.weight.any()
    # Worked example: 20% exploration over six choices leaves 0.8 + 0.2 / 6 for the rule.
    prior = Roster(experiment.architecture, 1, 2).brain(UnitType.TANK).prior
    assert np.exp(prior[6]) == pytest.approx([0.2 / 6, 0.8 + 0.2 / 6])


@pytest.mark.parametrize("name", ("tactical", "squad"))
def test_the_base_reference_always_follows_its_policy(tmp_path, frozen, name):
    experiment = load(varied(tmp_path, frozen, base_policy=name, max_steps=40))
    brains = evaluation.pure_base(experiment).model.brain
    rule, units = opponents(experiment)[f"fixed/{name}"], experiment.scenario.units
    assert rule(UnitType.SHIP).controller == brains(UnitType.SHIP).base == name
    game = Game(experiment.scenario.world, units, [brains(u.unit_type) for u in units], seed=5)
    while not game.over:
        actions = game.decide()
        assert {game.choice(unit_id) for unit_id in actions} == {0}
        game.step(actions)


def test_choices_collect_every_reward_until_the_next_one(experiment):
    candidate = initial(experiment.settings, experiment.architecture).population[0]
    matches = collect(experiment.scenario, candidate, "train", [Trial(7, "fixed/tactical")],
                      opponents(experiment), 1, training=True)
    assert [match.side for match in matches] == [0, 1] and any(m.score for m in matches)
    for match in matches:
        assert sum(match.actions.values()) > 0
        for trajectory in match.trajectories.values():
            assert len(trajectory.steps) < len(match.rewards)
            total = fsum((*trajectory.rewards, *trajectory.tail_rewards))
            assert total == pytest.approx(match.score)


@pytest.mark.parametrize("command", ("centralized", "independent"))
def test_a_commanded_unit_chooses_at_every_tick(tmp_path, frozen, command):
    experiment = load(commanded(tmp_path, frozen, command, max_steps=60))
    candidate = initial(experiment.settings, experiment.architecture).population[0]
    randomize(candidate.model)
    trials = [Trial(5, "fixed/squad"), Trial(6, "fixed/past")]
    matches, again = (
        collect(experiment.scenario, candidate, "train", trials, opponents(experiment), workers,
                training=True) for workers in (1, 3))
    assert [m.rewards for m in matches] == [m.rewards for m in again]
    for match in matches:
        assert len(match.trajectories) == 8
        for trajectory in match.trajectories.values():
            assert len(trajectory.steps) + len(trajectory.tail_rewards) == len(match.rewards)


@pytest.fixture(scope="module", params=("centralized", "independent"))
def lists(request, tmp_path_factory, frozen):
    """A random network with lists and its experience of four matches."""
    folder = tmp_path_factory.mktemp("lists")
    experiment = load(commanded(folder, frozen, request.param, max_steps=60, policy_schema=3))
    candidate = initial(experiment.settings, experiment.architecture).population[0]
    randomize(candidate.model)
    trials = [Trial(5, "fixed/squad"), Trial(6, "fixed/past")]
    matches, again = (
        collect(experiment.scenario, candidate, "train", trials, opponents(experiment), workers,
                training=True) for workers in (1, 3))
    assert [m.rewards for m in matches] == [m.rewards for m in again]
    return experiment, candidate, matches


def test_networks_with_lists_record_every_choice(lists):
    _, _, matches = lists
    for match in matches:
        assert not match.trajectories
        assert sum(map(len, match.choices.values())) == sum(match.actions.values())
        for choices in match.choices.values():
            assert len(choices.enemy) == choices.enemy_count.sum()
            assert len(choices.ally) == choices.ally_count.sum()
            assert choices.tick.max() < len(match.rewards)
            fixed = choices.action < FIXED
            assert choices.legal[fixed, choices.action[fixed]].all()
            assert (choices.action[~fixed] - FIXED < choices.enemy_count[~fixed]).all()


@pytest.mark.parametrize("kind", ("tank", "ship", "drone"))
def test_the_learning_step_has_the_gradient_of_pytorch(lists, kind):
    # Older probabilities differ from the current ones, so that some ratios reach the clip.
    _, candidate, matches = lists
    head, stream = candidate.model.types[kind].execution, np.random.default_rng(3)
    choices = matches[0].choices[kind]
    count = len(choices)
    old = np.minimum(choices.log_prob + stream.normal(0, 0.3, count), 0).astype(np.float32)
    choices = replace(choices, log_prob=old)
    advantage, target = stream.normal(size=(2, count)).astype(np.float32)
    weights = head.flat()
    slope = np.zeros_like(weights)
    sums = gradient(weights, choices, advantage, target, clip=0.2, scale=1 / count, into=slope)

    head.zero_grad()
    log_probs, values = head(choices)
    chosen = log_probs.gather(1, torch.from_numpy(choices.action).long()[:, None]).squeeze(1)
    ratio, gain = (chosen - torch.from_numpy(old)).exp(), torch.from_numpy(advantage)
    clipped = ratio.clamp(0.8, 1.2)
    assert (clipped != ratio).any()
    policy_loss = -torch.minimum(ratio * gain, clipped * gain).mean()
    value_loss = (values - torch.from_numpy(target)).square().mean()
    (policy_loss + 0.5 * value_loss).backward()
    expected = np.concatenate([part.numpy().ravel() for layer in head.children()
                               for part in (layer.weight.grad.T, layer.bias.grad)])
    head.zero_grad(set_to_none=True)
    assert np.allclose(slope, expected, atol=1e-5)
    assert np.divide(sums, count) == pytest.approx(
        (policy_loss.item(), value_loss.item()), abs=1e-5)


def test_learning_raises_the_probability_of_rewarded_choices(lists):
    _, candidate, matches = lists
    source = candidate.model.types["tank"].execution
    head = type(source)(source.critic.in_features, 0)
    head.load_state_dict(source.state_dict())
    choices = matches[0].choices["tank"]
    before = head.flat()
    fit(head, [(choices, [1.0] + [0.0] * len(matches[0].rewards))], learning_rate=0.01, epochs=3,
        gamma=0.5, clip=0.2)
    assert not np.array_equal(before, head.flat())
    first = np.flatnonzero(choices.tick == 0)
    with torch.no_grad():
        log_probs, _ = head(choices)
    gained = log_probs[first, choices.action[first].astype(int)].numpy() - choices.log_prob[first]
    assert gained.mean() > 0


def test_returns_discount_the_rewards_that_follow():
    # From the first tick: 1 + 0.5 * 0 + 0.25 * 2 = 1.5.
    assert returns([1.0, 0.0, 2.0], 0.5).tolist() == [1.5, 1.0, 2.0]


def test_a_drift_between_the_simulator_and_the_network_is_caught(experiment, monkeypatch):
    candidate = initial(experiment.settings, experiment.architecture).population[0]
    other = Roster(experiment.architecture, 1, 2)
    randomize(other)
    monkeypatch.setattr(candidate.model, "brain", other.brain)
    with pytest.raises(RuntimeError, match="disagrees"):
        collect(experiment.scenario, candidate, "train", [Trial(7, "fixed/pursuit")],
                opponents(experiment), 1, training=True)
    with pytest.raises(ValueError, match="training"):
        collect(experiment.scenario, candidate, "test", [], {}, 1, training=True)


def test_a_drift_of_a_network_with_lists_is_caught(lists, monkeypatch):
    experiment, candidate, _ = lists
    other = Roster(experiment.architecture, 1, 2)
    randomize(other, seed=5)
    monkeypatch.setattr(candidate.model, "brain", other.brain)
    with pytest.raises(RuntimeError, match="disagrees"):
        collect(experiment.scenario, candidate, "train", [Trial(7, "fixed/pursuit")],
                opponents(experiment), 1, training=True)


def test_a_trained_network_uses_its_own_experience_only(experiment):
    candidate = initial(experiment.settings, experiment.architecture).population[0]
    match = collect(experiment.scenario, candidate, "train", [Trial(7, "fixed/pursuit")],
                    opponents(experiment), 1, training=True)[0]
    batch = [t for (kind, _, _), t in match.trajectories.items() if kind == "tank"]
    head = candidate.model.types["tank"].execution
    before, options = head.fingerprint(), dict(learning_rate=0.01, epochs=1, gamma=1.0, clip=0.2)
    update(head, batch[0].version, batch, **options)
    assert head.fingerprint() != before
    with pytest.raises(ValueError, match="current version"):
        update(head, batch[0].version, batch, **options)


def test_tactical_mix_and_opponents(experiment):
    fixed = opponents(experiment)
    assert set(fixed) == {"fixed/pursuit", "fixed/tactical"}
    settings = experiment.settings
    population = initial(settings, experiment.architecture).population
    pool = training_pool(fixed, population, (), bind=lambda roster: roster.brain)
    names = [t.opponent for t in tactical_mix_v1(settings, pool, Stream.ROLLOUT, 1, 8)]
    assert names.count("fixed/tactical") == 4 and names.count("current/init-0") == 4
    fitness = tactical_mix_v1(settings, pool, Stream.FITNESS, 1, 4)
    assert {t.opponent for t in fitness} == {"fixed/tactical"}


def test_frozen_opponents_keep_their_weights_and_their_rule(tmp_path, frozen):
    experiment = load(varied(tmp_path, frozen))
    pool = opponents(experiment)
    assert set(pool) == {"fixed/past", "fixed/pursuit", "fixed/squad", "fixed/tactical"}
    roster = pool["fixed/past"].__self__
    saved = torch.load(frozen[0], weights_only=True)["population"][0]
    assert roster.fingerprint() == saved["fingerprint"]
    assert not any(parameter.requires_grad for parameter in roster.parameters())
    # The frozen network was trained on the tactical policy. The new one starts from squad.
    assert pool["fixed/past"](UnitType.TANK).base == "tactical"
    population = initial(experiment.settings, experiment.architecture).population
    assert population[0].model.brain(UnitType.TANK).base == "squad"


def test_each_block_mixes_every_family(tmp_path, frozen):
    # Worked example: 32 games per side are 8 squad, 4 tactical, 4 pursuit, 8 frozen,
    # 4 current, 4 past.
    trained = {"one": entry(frozen[0]), "two": entry(frozen[1])}
    experiment = load(varied(tmp_path, frozen, trained_opponents=trained))
    settings, fixed = experiment.settings, opponents(experiment)
    population = initial(settings, experiment.architecture).population
    pool = training_pool(fixed, population, (), bind=lambda roster: roster.brain)
    trials = varied_mix_v2(settings, pool, Stream.ROLLOUT, 1, 32)
    assert Counter(trial.opponent for trial in trials) == {
        "fixed/squad": 8, "fixed/tactical": 4, "fixed/pursuit": 4, "fixed/one": 4,
        "fixed/two": 4, "current/init-0": 8,
    }
    assert len({trial.seed for trial in trials}) == 32
    # Worked example: version 3 turns four of the squad games into pursuit games.
    more_pursuit = varied_mix_v3(settings, pool, Stream.ROLLOUT, 1, 32)
    assert Counter(trial.opponent for trial in more_pursuit) == {
        "fixed/squad": 4, "fixed/tactical": 4, "fixed/pursuit": 8, "fixed/one": 4,
        "fixed/two": 4, "current/init-0": 8,
    }
    assert [trial.seed for trial in more_pursuit] == [trial.seed for trial in trials]
    with pytest.raises(ValueError, match="eight"):
        varied_mix_v2(settings, pool, Stream.ROLLOUT, 1, 4)
    del pool["fixed/one"], pool["fixed/two"]
    with pytest.raises(ValueError, match="frozen"):
        varied_mix_v2(settings, pool, Stream.ROLLOUT, 1, 8)


def test_training_can_meet_only_the_best_rules(tmp_path, frozen):
    experiment = load(CONFIGS / "pilot16_rules_centralized.yaml")
    settings, pool = experiment.settings, opponents(experiment)
    assert set(pool) == {"fixed/pursuit", "fixed/squad", "fixed/tactical"}
    # Worked example: 32 games per side are 16 against squad and 16 against tactical.
    trials = best_rules_v1(settings, pool, Stream.ROLLOUT, 1, 32)
    assert Counter(trial.opponent for trial in trials) == {"fixed/squad": 16, "fixed/tactical": 16}
    # The scenarios are those of the other schedules with the same seed and generation.
    mixed = varied_mix_v3(settings, {**pool, "fixed/one": None, "current/a": None},
                          Stream.ROLLOUT, 1, 32)
    assert [trial.seed for trial in trials] == [trial.seed for trial in mixed]
    fitness = best_rules_v1(settings, pool, Stream.FITNESS, 1, 2)
    assert {trial.opponent for trial in fitness} == {"fixed/squad", "fixed/tactical"}
    with pytest.raises(ValueError, match="best rules"):
        best_rules_v1(settings, {"fixed/squad": None}, Stream.ROLLOUT, 1, 2)
    with pytest.raises(ValueError, match="fields"):  # Frozen networks would never be met.
        load(write_config(tmp_path / "both.yaml", CONFIGS / "pilot16_rules_centralized.yaml",
                          trained_opponents={"past": entry(frozen[0])}))


def test_training_can_mix_the_best_rules_and_frozen_networks():
    settings = load(CONFIGS / "pilot16_rules_centralized.yaml").settings
    pool = dict.fromkeys(("fixed/squad", "fixed/tactical", "fixed/pursuit", "current/x",
                          "fixed/a", "fixed/b", "fixed/c", "fixed/d"))
    # Worked example: of 32 games per side, 8 are against each script and 4 against each network.
    trials = best_opponents_v1(settings, pool, Stream.ROLLOUT, 1, 32)
    assert Counter(trial.opponent for trial in trials) == {
        "fixed/squad": 8, "fixed/tactical": 8, **{f"fixed/{name}": 4 for name in "abcd"}}
    rules = best_rules_v1(settings, pool, Stream.ROLLOUT, 1, 32)
    assert [trial.seed for trial in trials] == [trial.seed for trial in rules]
    fitness = best_opponents_v1(settings, pool, Stream.FITNESS, 1, 6)
    assert {trial.opponent for trial in fitness} == set(pool) - {"fixed/pursuit", "current/x"}
    with pytest.raises(ValueError, match="frozen network"):
        best_opponents_v1(settings, dict.fromkeys(("fixed/squad", "fixed/tactical")),
                          Stream.ROLLOUT, 1, 4)


def test_the_third_pilot_only_changes_the_opponents_of_the_second():
    for name in ("rules_centralized", "rules_independent",
                 "horizon_centralized", "horizon_independent"):
        before, after = (yaml.safe_load((CONFIGS / f"pilot16_{kind}{name}.yaml").read_text())
                         for kind in ("", "mixed_"))
        trained = after.pop("trained_opponents")
        assert sorted(trained) == ["centralized_911", "centralized_912",
                                   "independent_911", "independent_912"]
        assert after.pop("opponent_schedule") == "best_opponents_v1"
        assert before.pop("opponent_schedule") == "best_rules_v1"
        assert after == before


def test_the_campaign_of_16_units_follows_the_recipe_of_the_pilots():
    for command in ("centralized", "independent"):
        for part, pilot, length in (("campaign16_start", "pilot16_horizon", 720),
                                    ("campaign16", "pilot16_mixed_horizon", 1680)):
            ours, tested = (yaml.safe_load((CONFIGS / f"{name}_{command}.yaml").read_text())
                            for name in (part, pilot))
            assert ours["erl"].pop("generations") == length
            assert tested["erl"].pop("generations") == 720
            assert ours == tested


def test_the_pilot_of_32_units_follows_the_recipe_of_16():
    for command in ("centralized", "independent"):
        ours, recipe, design = (yaml.safe_load((CONFIGS / f"{name}_{command}.yaml").read_text())
                                for name in ("pilot32", "campaign16_start", "campaign32"))
        # Worked example: 16 scenarios from both seats are 32 games, 16 against each script.
        assert (ours["erl"].pop("rollout_episodes"), ours["erl"].pop("gamma")) == (16, 0.99)
        del recipe["erl"]["rollout_episodes"], recipe["erl"]["gamma"]
        for field in ("game_config", "training_map", "unit_config", "groups", "max_steps"):
            assert ours.pop(field) == design[field] != recipe.pop(field)
        assert ours == recipe


def test_the_second_pilot_changes_one_thing_at_a_time():
    near, near_alone, far, far_alone = (load(CONFIGS / f"pilot16_{name}.yaml") for name in (
        "rules_centralized", "rules_independent", "horizon_centralized", "horizon_independent"))
    assert (near.settings.gamma, far.settings.gamma) == (0.98, 0.986)
    assert replace(far.settings, gamma=0.98) == near.settings == near_alone.settings
    assert far.settings == far_alone.settings and near.settings.generations == 720
    assert far.scenario == near.scenario == near_alone.scenario == far_alone.scenario
    assert near.architecture == far.architecture
    assert near_alone.architecture == far_alone.architecture
    assert replace(near_alone.architecture, command="centralized") == near.architecture


@pytest.mark.parametrize("kind", ("tactical", "squad", "centralized", "independent",
                                  "centralized lists"))
def test_runs_resume_identically_and_can_become_opponents(tmp_path, frozen, kind):
    budget = {"erl": {"generations": 2}}
    if kind == "tactical":
        config = write_config(tmp_path / "tactical.yaml", **budget)
    elif kind == "squad":
        config = varied(tmp_path, frozen, **budget)
    else:
        command, _, network = kind.partition(" ")
        config = commanded(tmp_path, frozen, command, **budget,
                           policy_schema=3 if network else 2)
        kind = command
    run(config, tmp_path / "a", until=1)
    resumed = run(config, tmp_path / "a", resume=True)
    full = run(config, tmp_path / "b")
    champion = full.population[0].model
    assert resumed.population[0].model.fingerprint() == champion.fingerprint()
    report = json.loads((tmp_path / "b" / "generation-2.json").read_text())
    assert (report["champion"], report["updates"][0]["source"]) == ("ppo-2-0", "ppo-1-0")
    experiment = load(config)
    brain = trained_opponent(experiment, tmp_path / "a" / "generation-2.pt")(UnitType.SHIP)
    assert brain.base == ("tactical" if kind == "tactical" else "squad")
    commands = ("centralized", "independent")
    assert brain.controller == (kind if kind in commands else "tactical_maneuvers")
    # Exported networks can be reloaded one by one, into the same settings only.
    target = Roster(experiment.architecture, 1, 2).types["tank"]
    restore_head(tmp_path / "a" / "tank-execution.pt", target, "execution")
    assert target.execution.fingerprint() == champion.types["tank"].execution.fingerprint()
    other = Roster(replace(experiment.architecture, rule_exploration=0.3), 1, 2).types["tank"]
    with pytest.raises(ValueError, match="Incompatible"):
        restore_head(tmp_path / "a" / "tank-execution.pt", other, "execution")


def test_checkpoints_can_be_compared_with_the_champion(tmp_path):
    config = write_config(tmp_path / "tactical.yaml", erl={"generations": 2})
    run(config, tmp_path / "run", seed=43)
    report = evaluation.evaluate(config, tmp_path / "run", tmp_path / "result.json",
                                 counts={"tactical": 2, "pursuit": 1}, checkpoints=(1,))
    assert report["checkpoints"]["1"]["version"] == "ppo-1-0"
    assert report["seed"] == 43 and len(report["untrained"]["scores"]) == 6
    assert set(report["champion_minus_checkpoints"]["1"]) == {"fixed/tactical", "fixed/pursuit"}
    assert set(report["champion"]["by_seat"]) == {"fixed/tactical", "fixed/pursuit"}
    seeds = {trial["seed"] for trial in report["trials"]}
    assert len(seeds) == 3 and not seeds & {
        derive(43, stream, g, i) for stream in Stream for g in (0, 2) for i in range(20)}
    with pytest.raises(FileExistsError):
        evaluation.evaluate(config, tmp_path / "run", tmp_path / "result.json",
                            counts={"pursuit": 1})
    with pytest.raises(ValueError, match="Checkpoints"):
        evaluation.evaluate(config, tmp_path / "run", tmp_path / "other.json",
                            counts={"tactical": 1}, checkpoints=(2,))


@pytest.mark.parametrize("schedule", ("varied_mix_v2", "varied_mix_v3"))
def test_run_archives_opponents_and_evaluation_rejects_known_ones(tmp_path, frozen, schedule):
    config = varied(tmp_path, frozen, opponent_schedule=schedule)
    run(config, tmp_path / "run")
    assert (tmp_path / "run" / "opponent-past.pt").read_bytes() == frozen[0].read_bytes()
    protocol = json.loads((tmp_path / "run" / "manifest.json").read_text())["protocol"]
    assert protocol["inputs_sha256"]["opponent-past.pt"] == entry(frozen[0])["sha256"]
    assert protocol["architecture"]["maneuver_ticks"] == 8 and protocol["game_revision"] == 11
    report = evaluation.evaluate(config, tmp_path / "run", tmp_path / "result.json",
                                 counts={"past": 1, "new": 1}, unseen={"new": frozen[1]},
                                 base=True)
    assert set(report["champion_minus_base"]) == {"fixed/past", "fixed/new"}
    assert set(report["champion"]["by_seat"]) == {"fixed/past", "fixed/new"}
    assert report["unseen_opponents_sha256"] == {"fixed/new": entry(frozen[1])["sha256"]}
    with pytest.raises(ValueError, match="already used"):
        evaluation.evaluate(config, tmp_path / "run", tmp_path / "other.json",
                            counts={"new": 1}, unseen={"new": frozen[0]})


def test_an_untouched_roster_can_be_validated(tmp_path):
    config = write_config(tmp_path / "tactical.yaml")
    report = evaluate_only(config, tmp_path / "validation")
    assert report["optimizer_steps"] == 0 and report["metrics"]["episodes"] > 0
    assert (tmp_path / "validation" / "source.zip").is_file()


def test_paired_difference_averages_seats_before_uncertainty():
    trials = (Trial(1, "fixed/pursuit"), Trial(2, "fixed/pursuit"))
    result = evaluation.paired_difference([0.2, 0.0, 0.4, 0.2], [0.0, 0.0, 0.0, 0.0], trials)
    row = result["fixed/pursuit"]
    assert row["mean"] == pytest.approx(0.2) and row["standard_error"] == pytest.approx(0.1)


def test_fixture_sets_do_not_share_seeds():
    counts = {"pursuit": 48, "squad": 8}
    first, second = (evaluation.fixtures(42, counts, number) for number in (1, 2))
    assert len({trial.seed for trial in (*first, *second)}) == 112
    with pytest.raises(ValueError, match="numbered"):
        evaluation.fixtures(42, {"pursuit": 1}, 0)


@pytest.mark.parametrize("change", (
    {"maneuver_ticks": 0}, {"maneuver_ticks": True}, {"rule_exploration": 0},
    {"rule_exploration": 1.0}, {"version": 5}, {"opponent_schedule": "contact_mix_v3"},
    {"execution_mode": "rule_residual"}, {"game_revision": 10}, {"policy_schema": 1},
    {"train_goals": True}, {"max_steps": 0}, {"train_types": ["plane"]}, {"extra": 1},
    {"erl": {"rollout_episodes": 6}}, {"erl": {"history_size": 0}},
    {"erl": {"validation_episodes": 3}}, {"erl": {"fixed_weight": 1}},
    {"game_config": str(CONFIGS / "example.yaml")}, {"game_config": str(CONFIGS / "terrain.yaml")},
))
def test_invalid_profiles_are_rejected(tmp_path, change):
    with pytest.raises(ValueError):
        load(write_config(tmp_path / "invalid.yaml", **change))


@pytest.mark.parametrize("change", (
    {"trained_opponents": {}}, {"opponent_schedule": "tactical_mix_v1"},
    {"erl": {"rollout_episodes": 4}}, {"base_policy": "clever"}, {"version": 7},
    {"simulator": "python"},
))
def test_invalid_varied_profiles_are_rejected(tmp_path, frozen, change):
    with pytest.raises(ValueError):
        load(varied(tmp_path, frozen, **change))


def test_invalid_commands_are_rejected(tmp_path, frozen):
    with pytest.raises(ValueError, match="command"):
        load(commanded(tmp_path, frozen, "general"))


def test_a_changed_checkpoint_or_reserved_name_is_rejected(tmp_path, frozen):
    wrong = {"past": {**entry(frozen[0]), "sha256": "0" * 64}}
    with pytest.raises(ValueError, match="sha256"):
        load(varied(tmp_path, frozen, trained_opponents=wrong))
    with pytest.raises(ValueError, match="names"):
        load(varied(tmp_path, frozen, trained_opponents={"tactical": entry(frozen[0])}))


def test_long_profile_only_changes_the_number_of_generations(experiment):
    long = load(TACTICAL.with_stem(f"{TACTICAL.stem}_long"))
    assert long.settings.generations == 160
    assert replace(long.settings, generations=24) == experiment.settings
    assert long.architecture == experiment.architecture
    assert long.opponent_schedule == experiment.opponent_schedule


@pytest.mark.parametrize("profile", (
    ("pilot8_centralized", "pilot8_independent"),
    ("campaign8_centralized", "campaign8_independent"),
    ("campaign16_start_centralized", "campaign16_start_independent"),
    ("campaign16_centralized", "campaign16_independent"),
    ("pilot32_centralized", "pilot32_independent"),
))
def test_a_centralized_profile_and_its_control_differ_only_in_command(monkeypatch, profile):
    # The frozen opponents are generated files outside source control.
    monkeypatch.setattr("gmcs.individual.experiment._trained_opponents", lambda *_: {})
    central, alone = (load(CONFIGS / f"{name}.yaml") for name in profile)
    commands = central.architecture.command, alone.architecture.command
    assert commands == ("centralized", "independent")
    assert replace(central.architecture, command="independent") == alone.architecture
    assert central.settings == alone.settings
    networks = [Roster(e.architecture, 3, 4) for e in (central, alone)]
    assert networks[0].fingerprint() == networks[1].fingerprint()


@pytest.mark.parametrize("units", (16, 32, 64))
def test_larger_campaigns_keep_the_density_the_mix_and_the_rules(monkeypatch, units):
    monkeypatch.setattr("gmcs.individual.experiment._trained_opponents", lambda *_: {})
    small = load(CONFIGS / "campaign8_centralized.yaml")
    large = load(CONFIGS / f"campaign{units}_centralized.yaml")
    first, second = small.scenario, large.scenario
    assert second.composition == {kind: units // 8 * n for kind, n in first.composition.items()}
    assert second.specs == first.specs and len(second.groups) == units // 8
    # The pilots at 16 units chose a longer horizon and a training in two parts.
    chosen = {"gamma": 0.98, "generations": 2400} if units == 16 else {}
    assert replace(large.settings, rollout_episodes=32, **chosen) == small.settings
    assert replace(large.architecture, capacity=8) == small.architecture
    room = [s.terrain.size ** 2 / len(s.units) for s in (first, second)]
    assert room[1] == pytest.approx(room[0], rel=0.02)
    # Every unit of team 0 starts near a group, on both flanks.
    for unit in second.units[:units]:
        assert min(sum(abs(a - b) for a, b in zip(unit.position, group))
                   for group in second.groups) <= 8
    ratio = second.max_steps / first.max_steps
    assert ratio == pytest.approx(second.terrain.size / first.terrain.size, rel=0.01)


def bigger(folder, frozen, command="centralized", **changes):
    """A tiny profile for 16 units a team."""
    return commanded(folder, frozen, command, game_config=str(CONFIGS / "front_16_game.yaml"),
                     unit_config=str(CONFIGS / "units_rev10_16.yaml"), max_steps=60,
                     training_map=str(CONFIGS / "front_16.yaml"), groups=[[35, 13], [35, 31]],
                     **changes)


@pytest.mark.parametrize("command", ("", "centralized", "independent"))
def test_a_network_for_8_units_can_oppose_a_team_of_16(tmp_path, frozen, command):
    path = frozen[0]
    if command:
        run(commanded(tmp_path, frozen, command), tmp_path / "small", seed=1)
        path = tmp_path / "small" / "generation-1.pt"
    trained = {"small": entry(path)}
    large = load(bigger(tmp_path, frozen, trained_opponents=trained))
    pool = opponents(large)
    assert pool["fixed/small"](UnitType.TANK).capacity == 8
    candidate = initial(large.settings, large.architecture).population[0]
    trials = [Trial(5, "fixed/small")]
    matches = collect(large.scenario, candidate, "train", trials, pool, 1, training=True)
    assert len(matches) == 2 and all(len(m.trajectories) == 16 for m in matches)


def test_a_network_with_lists_continues_with_another_team_size(tmp_path, frozen, monkeypatch):
    small = commanded(tmp_path, frozen, "centralized", policy_schema=3)
    run(small, tmp_path / "small", seed=1)
    champion = tmp_path / "small" / "generation-1.pt"
    config = bigger(tmp_path, frozen, policy_schema=3,
                    trained_opponents={"small": entry(champion)})
    run(config, tmp_path / "large", seed=2, start=champion)
    first = torch.load(tmp_path / "large" / "generation-0.pt", weights_only=True)
    trained = torch.load(champion, weights_only=True)["population"][0]["fingerprint"]
    assert first["population"][0]["fingerprint"] == trained
    assert first["protocol"]["start_sha256"] == entry(champion)["sha256"]
    assert first["protocol"]["groups"] == [[35, 13], [35, 31]]
    # The command line passes the network on, and a stopped run resumes the same way.
    line = ["gmcs", str(config), "--seed", "2", "--start", str(champion), "--output",
            str(tmp_path / "line")]
    monkeypatch.setattr("sys.argv", line)
    main()
    again = torch.load(tmp_path / "line" / "generation-0.pt", weights_only=True)
    assert again["population"][0]["fingerprint"] == trained
    monkeypatch.setattr("sys.argv", [*line, "--resume"])
    main()
    with pytest.raises(ValueError, match="same kind"):
        run(bigger(tmp_path, frozen, "independent", policy_schema=3), tmp_path / "wrong",
            seed=2, start=champion)
    with pytest.raises(ValueError, match="groups"):
        load(commanded(tmp_path, frozen, "centralized", groups=[]))


def test_networks_saved_under_the_first_name_of_centralized_control_still_play(tmp_path, frozen):
    config = commanded(tmp_path, frozen, "centralized")
    run(config, tmp_path / "run", seed=1)
    path = tmp_path / "run" / "generation-1.pt"
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint["protocol"]["architecture"]["command"] == "centralized"
    checkpoint["protocol"]["architecture"]["command"] = "hive"
    torch.save(checkpoint, tmp_path / "old.pt")
    brain = trained_opponent(load(config), tmp_path / "old.pt")(UnitType.TANK)
    assert brain.controller == "centralized"


def test_the_comparison_rule_needs_a_gap_larger_than_the_spread_between_networks():
    # Worked example: three centralized networks win their duels by 0.10, 0.12 and 0.14 on average,
    # from both seats, and are level on outside opponents.
    duels = [[[gain, gain]] * 3 for gain in (0.10, 0.12, 0.14)]
    result = comparison.decide(duels, [0.01, 0.0, -0.01])
    assert result["verdict"] == "centralized" and result["duels"] == pytest.approx(0.12)
    error = 0.02 / 3 ** 0.5
    assert result["duels_95"] == pytest.approx([0.12 - 4.303 * error, 0.12 + 4.303 * error])
    lost = [[[-a, -b] for a, b in row] for row in duels]
    assert comparison.decide(lost, [0.0, 0.01, -0.01])["verdict"] == "independent"
    # Networks that differ too much, one losing seat, or a clear loss elsewhere: undecided.
    uneven = [[[gain, gain]] * 3 for gain in (-0.10, 0.12, 0.34)]
    one_seat = [[[gain + 0.2, gain - 0.2]] * 3 for gain in (0.10, 0.12, 0.14)]
    assert comparison.decide(uneven, [0.0, 0.01, -0.01])["verdict"] == "undecided"
    assert comparison.decide(one_seat, [0.0, 0.01, -0.01])["verdict"] == "undecided"
    assert comparison.decide(duels, [-0.10, -0.11, -0.12])["verdict"] == "undecided"
    with pytest.raises(ValueError, match="same number"):
        comparison.decide(duels[:2], [0.0, 0.0, 0.0])


def test_trained_centralized_and_independent_teams_can_be_compared(tmp_path, frozen):
    networks = []
    for command in ("centralized", "independent"):
        config = commanded(tmp_path, frozen, command)
        for seed in (1, 2):
            run(config, tmp_path / f"{command}-{seed}", seed=seed)
            networks.append(tmp_path / f"{command}-{seed}" / "generation-1.pt")
    options = {"fixture_set": 1, "games": 2, "workers": 1}
    report = comparison.compare(config, networks[:2], networks[2:], {"new": frozen[1]}, **options)
    scores = report["outside_scores"]["centralized"][0]
    assert set(scores) == {"squad", "tactical", "pursuit", "new"}
    assert [len(row) for row in report["duel_scores"]] == [2, 2]
    with pytest.raises(ValueError, match="already used"):
        comparison.compare(config, networks[:2], networks[2:], {"new": frozen[0]}, **options)
