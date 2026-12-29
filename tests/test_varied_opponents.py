"""Training against scripted, frozen, current and past opponents (profile version 7)."""

import importlib.util
import json
import shutil
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from gmcs.erl.opponents import Stream, training_pool  # noqa: E402
from gmcs.individual.experiment import load, opponents, run, trained_opponent  # noqa: E402
from gmcs.individual.opponents import varied_mix_v1, varied_mix_v2  # noqa: E402
from gmcs.individual.training import initial  # noqa: E402
from gmcs.policies import UnitDecisionInput  # noqa: E402
from gmcs.session import GameSession  # noqa: E402
from gmcs.squad_policy import SquadPolicy  # noqa: E402
from gmcs.tactical_policy import TacticalPolicy  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SPEC = importlib.util.spec_from_file_location(
    "evaluate_rule_residual", CONFIGS.parent / "scripts" / "evaluate_rule_residual.py")
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


def write_config(path, **changes):
    data = yaml.safe_load((CONFIGS / "individual_rev11_tactical_ppo.yaml").read_text())
    for key in ("game_config", "unit_config", "training_map"):
        data[key] = str(CONFIGS / data[key])
    data["max_steps"] = 3
    data["erl"].update(generations=1, rollout_episodes=4, epochs=1)
    data["erl"].update(changes.pop("erl", {}))
    data.update(changes)
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    """Train two tiny networks to serve as frozen opponents."""
    torch.set_num_threads(1)
    folder = tmp_path_factory.mktemp("frozen")
    config = write_config(folder / "source.yaml")
    for seed in (1, 2):
        run(config, folder / str(seed), seed=seed)
    return [folder / str(seed) / "generation-1.pt" for seed in (1, 2)]


def entry(path):
    return {"checkpoint": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def squad(folder, frozen, **changes):
    return varied(folder, frozen, **{"version": 8, "base_policy": "squad",
                                     "simulator": "python",
                                     "opponent_schedule": "varied_mix_v2", **changes})


def varied(folder, frozen, **changes):
    return write_config(folder / "varied.yaml", **{
        "version": 7, "opponent_schedule": "varied_mix_v1",
        "trained_opponents": {"past": entry(frozen[0])}, "erl": {"rollout_episodes": 8}, **changes,
    })


def test_frozen_opponents_keep_the_weights_of_their_checkpoint(tmp_path, frozen):
    experiment = load(varied(tmp_path, frozen))
    pool = opponents(experiment)
    assert set(pool) == {"fixed/past", "fixed/pursuit", "fixed/tactical"}
    roster = pool["fixed/past"].__self__
    saved = torch.load(frozen[0], weights_only=True)["population"][0]
    assert roster.fingerprint() == saved["fingerprint"]
    assert not any(parameter.requires_grad for parameter in roster.parameters())
    assert pool["fixed/past"]("tank", 0) is not pool["fixed/past"]("tank", 0)


def test_each_block_mixes_every_family(tmp_path, frozen):
    # Worked example: 32 games per side are 8 tactical, 8 pursuit, 8 frozen, 4 current, 4 past.
    trained = {"one": entry(frozen[0]), "two": entry(frozen[1])}
    experiment = load(varied(tmp_path, frozen, trained_opponents=trained))
    settings, fixed = experiment.settings, opponents(experiment)
    population = initial(settings, experiment.architecture, experiment.scenario.specs).population
    pool = training_pool(fixed, population, (), bind=lambda roster: roster.agent)
    trials = varied_mix_v1(settings, pool, Stream.ROLLOUT, 1, 32)
    assert Counter(trial.opponent for trial in trials) == {
        "fixed/tactical": 8, "fixed/pursuit": 8, "fixed/one": 4, "fixed/two": 4,
        "current/init-0": 8,
    }
    assert len({trial.seed for trial in trials}) == 32
    with pytest.raises(ValueError, match="eight"):
        varied_mix_v1(settings, pool, Stream.ROLLOUT, 1, 4)
    del pool["fixed/one"], pool["fixed/two"]
    with pytest.raises(ValueError, match="frozen"):
        varied_mix_v1(settings, pool, Stream.ROLLOUT, 1, 8)


def test_run_archives_opponents_and_evaluation_rejects_known_ones(tmp_path, frozen):
    torch.set_num_threads(1)
    config = varied(tmp_path, frozen)
    run(config, tmp_path / "run")
    assert (tmp_path / "run" / "opponent-past.pt").read_bytes() == frozen[0].read_bytes()
    protocol = json.loads((tmp_path / "run" / "manifest.json").read_text())["protocol"]
    assert protocol["inputs_sha256"]["opponent-past.pt"] == entry(frozen[0])["sha256"]
    report = evaluation.evaluate(config, tmp_path / "run", tmp_path / "result.json",
                                 counts={"past": 1, "new": 1}, unseen={"new": frozen[1]},
                                 base=True)
    assert set(report["champion_minus_base"]) == {"fixed/past", "fixed/new"}
    assert set(report["champion"]["by_seat"]) == {"fixed/past", "fixed/new"}
    assert report["unseen_opponents_sha256"] == {"fixed/new": entry(frozen[1])["sha256"]}
    with pytest.raises(ValueError, match="already used"):
        evaluation.evaluate(config, tmp_path / "run", tmp_path / "other.json",
                            counts={"new": 1}, unseen={"new": frozen[0]})


@pytest.mark.parametrize("change", (
    {"trained_opponents": {}}, {"opponent_schedule": "tactical_mix_v1"},
    {"erl": {"rollout_episodes": 4}},
))
def test_invalid_varied_profiles_are_rejected(tmp_path, frozen, change):
    with pytest.raises(ValueError):
        load(varied(tmp_path, frozen, **change))


def test_a_changed_checkpoint_or_reserved_name_is_rejected(tmp_path, frozen):
    wrong = {"past": {**entry(frozen[0]), "sha256": "0" * 64}}
    with pytest.raises(ValueError, match="sha256"):
        load(varied(tmp_path, frozen, trained_opponents=wrong))
    with pytest.raises(ValueError, match="names"):
        load(varied(tmp_path, frozen, trained_opponents={"tactical": entry(frozen[0])}))


@pytest.mark.parametrize(("profile", "name"), ((varied, "tactical"), (squad, "squad")))
def test_the_base_reference_always_follows(tmp_path, frozen, profile, name):
    experiment = load(profile(tmp_path, frozen))
    roster = evaluation.pure_base(experiment).model
    policy = opponents(experiment)[f"fixed/{name}"]
    state = experiment.scenario.initial(5)
    session = GameSession(state, rules_revision=11, seed=5, time_step=0.5, max_steps=12)
    own = {u.unit_id: roster.agent(u.unit_type.value, u.unit_id) for u in state.units}
    rules = {u.unit_id: policy(u.unit_type.value, u.unit_id) for u in state.units}
    while session.outcome is None:
        actions = {}
        for uid, agent in own.items():
            inputs = UnitDecisionInput(session.report_for_unit(uid), session.action_mask(uid))
            stream, control = (np.random.default_rng([session.tick, uid]) for _ in range(2))
            actions[uid] = agent.decide(inputs, stream, autonomous=True)
            if agent.last:
                control.random()  # The maneuver choice uses one draw.
            assert actions[uid] == rules[uid].decide(inputs, control, autonomous=True)
        session.step(actions)


def test_squad_profile_starts_from_the_squad_policy(tmp_path, frozen):
    # Worked example: 32 games per side are 8 squad, 4 tactical, 4 pursuit, 8 frozen, 8 self-play.
    experiment = load(squad(tmp_path, frozen))
    settings, fixed = experiment.settings, opponents(experiment)
    population = initial(settings, experiment.architecture, experiment.scenario.specs).population
    assert type(population[0].model.agent("tank", 0).rule) is SquadPolicy
    assert type(fixed["fixed/squad"]("tank", 0)) is SquadPolicy
    # The frozen network was trained on the tactical policy and keeps it.
    assert type(fixed["fixed/past"]("tank", 0).rule) is TacticalPolicy
    pool = training_pool(fixed, population, (), bind=lambda roster: roster.agent)
    trials = varied_mix_v2(settings, pool, Stream.ROLLOUT, 1, 32)
    assert Counter(trial.opponent for trial in trials) == {
        "fixed/squad": 8, "fixed/tactical": 4, "fixed/pursuit": 4, "fixed/past": 8,
        "current/init-0": 8,
    }


@pytest.mark.parametrize("simulator", ("python", "native"))
def test_squad_runs_resume_and_can_become_opponents(tmp_path, frozen, simulator):
    if simulator == "native" and not any(map(shutil.which, ("cc", "gcc", "clang"))):
        pytest.skip("The native simulator needs a C compiler")
    torch.set_num_threads(1)
    config = squad(tmp_path, frozen, simulator=simulator,
                   erl={"rollout_episodes": 8, "generations": 2})
    run(config, tmp_path / "a", until=1)
    resumed = run(config, tmp_path / "a", resume=True)
    full = run(config, tmp_path / "b")
    assert resumed.population[0].model.fingerprint() == full.population[0].model.fingerprint()
    agent = trained_opponent(load(config), tmp_path / "a" / "generation-2.pt")
    assert type(agent("ship", 4).rule) is SquadPolicy


@pytest.mark.parametrize("change", (
    {"base_policy": "clever"}, {"version": 7}, {"opponent_schedule": "varied_mix_v1"},
    {"simulator": "fast"},
))
def test_invalid_squad_profiles_are_rejected(tmp_path, frozen, change):
    with pytest.raises(ValueError):
        load(squad(tmp_path, frozen, **change))
