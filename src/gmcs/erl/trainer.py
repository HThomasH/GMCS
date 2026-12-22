"""One population loop for PPO, self-play, evolution and held-out measurement."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from random import Random
from statistics import fmean
from time import perf_counter

from gmcs.erl.checkpoint import State
from gmcs.erl.collection import Policy, Trial, collect
from gmcs.erl.config import Settings
from gmcs.erl.evolution import breed
from gmcs.erl.fitness import evaluate
from gmcs.erl.opponents import Stream, derive, held_out, schedule, training_pool
from gmcs.erl.population import Candidate, initialize, rank
from gmcs.erl.ppo import update
from gmcs.training import Task


def start(task: Task, settings: Settings) -> State:
    return State(0, initialize(
        settings.population_size, task.inputs, task.actions, settings.hidden,
        derive(settings.seed, Stream.INITIAL), settings.device,
    ))


def _learn(
    settings: Settings, task: Task, source: Candidate, version: str,
    trials: tuple[Trial, ...], pool: Mapping[str, Policy],
) -> tuple[Candidate, dict]:
    episodes = collect(
        task, source.model, source.version, "train", trials, pool,
        training=True, workers=settings.workers,
    )
    trajectories = []
    for result in episodes:
        if result.trajectory is None:
            raise RuntimeError("Training collection must return a complete trajectory")
        trajectories.append(result.trajectory)
    # Opponents and history can still refer to the unmodified behavior model.
    model = deepcopy(source.model)
    losses = update(
        model, source.version, trajectories, learning_rate=settings.learning_rate,
        epochs=settings.epochs, gamma=settings.gamma, clip=settings.clip,
    )
    return Candidate(version, model), {
        "source": source.version, "version": version, "losses": losses,
        "episodes": len(episodes), "steps": sum(result.steps for result in episodes),
        "mean_return": fmean(sum(step.reward for step in t.steps) for t in trajectories),
        "optimizer_steps": settings.epochs,
    }


def advance(
    settings: Settings, task: Task, fixed: Mapping[str, Policy], state: State,
) -> tuple[State, dict]:
    return generation_step(
        settings, fixed, state, learn=partial(_learn, settings, task),
        score=partial(evaluate, task), bind=lambda model: model.choose,
    )


def generation_step(
    settings, fixed, state, *, learn, score, bind, schedule_fn=schedule, fixed_fitness=False,
) -> tuple[State, dict]:
    """Share selection and budgets across single-action and multi-agent collectors."""

    start_time = perf_counter()
    generation = state.generation + 1
    if generation > settings.generations:
        raise ValueError("Training budget exhausted")
    population = state.population
    protected = 0
    if state.generation and settings.evolution:
        protected = settings.elite_count
        population = breed(
            population, generation=generation, elite_count=protected,
            mutation_rate=settings.mutation_rate, mutation_std=settings.mutation_std,
            seed=derive(settings.seed, Stream.BREED, generation),
        )

    pool = training_pool(fixed, population, state.history, bind=bind)
    rollout = schedule_fn(
        settings, pool, Stream.ROLLOUT, generation,
        settings.rollout_episodes if settings.gradient_candidates else 0,
    )
    fitness_generation = 0 if fixed_fitness else generation
    fixtures = schedule_fn(
        settings, pool, Stream.FITNESS, fitness_generation, settings.fitness_episodes,
    )
    plans = {"rollout": rollout, "fitness": fixtures}
    # Prefer new offspring. Only explicit budgets larger than the offspring pool touch elites.
    rng = Random(derive(settings.seed, Stream.ALLOCATION, generation))
    slots = list(range(protected, len(population)))
    rng.shuffle(slots)
    slots.extend(rng.sample(range(protected), protected))
    candidates = list(population)
    updates = []
    for i in slots[:settings.gradient_candidates]:
        candidates[i], metrics = learn(
            population[i], f"ppo-{generation}-{i}", rollout, pool,
        )
        updates.append(metrics)

    fitness = score(candidates, "train", fixtures, pool, settings.workers)
    ranked = rank(candidates, {key: value["mean"] for key, value in fitness.items()})
    incumbent = state.population[0]
    if fixed_fitness and state.generation and incumbent.version in fitness:
        if fitness[incumbent.version]["mean"] == fitness[ranked[0].version]["mean"]:
            ranked = (incumbent, *(item for item in ranked if item.version != incumbent.version))
    champion = ranked[0]
    history = tuple(item for item in state.history if item.version != champion.version)
    history = (champion, *history)[:settings.history_size]
    report = {
        "generation": generation, "updates": updates, "fitness": fitness,
        "champion": champion.version,
        "seeds": {
            "initial": derive(settings.seed, Stream.INITIAL),
            "fitness": derive(settings.seed, Stream.FITNESS, fitness_generation),
            **{
                stream.name.lower(): derive(settings.seed, stream, generation)
                for stream in (Stream.BREED, Stream.ALLOCATION, Stream.ROLLOUT)
            },
        },
        "opponent_versions": sorted(pool),
        "fingerprints": {item.version: item.model.fingerprint() for item in ranked},
    }
    suites = [("validation", Stream.VALIDATION, settings.validation_episodes)]
    if generation == settings.generations:
        suites.append(("test", Stream.TEST, settings.test_episodes))
    for split, stream, count in suites:
        plans[split] = held_out(settings.seed, fixed, stream, count)
        report[split] = score(
            [champion], split, plans[split], fixed, settings.workers,
        )[champion.version]

    report["trials"] = {key: [asdict(t) for t in trials] for key, trials in plans.items()}
    measurements = [*updates, *fitness.values(), *(report[split] for split, _, _ in suites)]
    report["budget"] = {
        **{key: sum(record[key] for record in measurements) for key in ("episodes", "steps")},
        "optimizer_steps": sum(record["optimizer_steps"] for record in updates),
    }
    report["seconds"] = perf_counter() - start_time
    report["elapsed"] = state.elapsed + report["seconds"]
    return State(generation, ranked, history, report["elapsed"]), report
