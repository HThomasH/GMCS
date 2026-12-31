"""ERL callbacks for one roster of independently trained type models."""

from collections import Counter, defaultdict
from copy import deepcopy
from functools import partial
from math import fsum
from random import Random
from statistics import fmean

from gmcs.erl.checkpoint import State
from gmcs.erl.opponents import Stream, derive
from gmcs.erl.population import Candidate
from gmcs.erl.ppo import update
from gmcs.erl.trainer import generation_step
from gmcs.individual.learning import fit
from gmcs.individual.matches import collect
from gmcs.individual.opponents import (
    best_opponents_v1,
    best_rules_v1,
    tactical_mix_v1,
    varied_mix_v2,
    varied_mix_v3,
)
from gmcs.individual.policy import Roster

SCHEDULERS = {"tactical_mix_v1": tactical_mix_v1, "varied_mix_v2": varied_mix_v2,
              "varied_mix_v3": varied_mix_v3, "best_rules_v1": best_rules_v1,
              "best_opponents_v1": best_opponents_v1}


def initial(settings, architecture):
    rng = Random(derive(settings.seed, Stream.INITIAL))
    return State(0, tuple(
        Candidate(f"init-{i}", Roster(
            architecture, rng.getrandbits(63), settings.seed,
        ).to(settings.device))
        for i in range(settings.population_size)
    ))


def summarize(matches):
    by_opponent = defaultdict(list)
    counts = Counter()
    for match in matches:
        by_opponent[match.opponent].append(match.score)
        counts.update(match.actions)
    result = {
        "episodes": len(matches), "steps": sum(len(m.rewards) for m in matches),
        "mean": fmean(m.score for m in matches),
        "by_opponent": {key: fmean(values) for key, values in by_opponent.items()},
        "actions": dict(counts),
        "nonzero_rewards": sum(r != 0 for m in matches for r in m.rewards),
        "scores": [m.score for m in matches],
        "maps": [{"seed": m.map_seed, "sha256": m.layout} for m in matches[::2]],
    }
    result["matches"] = [
        {"side": m.side, "opponent": m.opponent, "score": m.score, **m.metrics} for m in matches
    ]
    return result


def evaluate(scenario, candidates, split, trials, pool, workers):
    return {
        item.version: summarize(collect(scenario, item, split, trials, pool, workers))
        for item in candidates
    }


def learn(settings, scenario, source, version, trials, pool):
    matches = collect(
        scenario, source, "train", trials, pool, settings.workers, training=True,
    )
    batches = defaultdict(list)
    for match in matches:
        for (kind, name, _), trajectory in match.trajectories.items():
            batches[kind, name].append(trajectory)
    model = deepcopy(source.model)
    losses = {}
    options = dict(learning_rate=settings.learning_rate, epochs=settings.epochs,
                   gamma=settings.gamma, clip=settings.clip)
    for kind in sorted({kind for match in matches for kind in match.choices}):
        batch = [(m.choices[kind], m.rewards) for m in matches if kind in m.choices]
        losses[f"{kind}/execution"] = {
            **fit(model.types[kind].execution, batch, **options),
            "trajectories": len(batch), "samples": sum(len(choices) for choices, _ in batch),
        }
    for (kind, name), batch in sorted(batches.items()):
        head = getattr(model.types[kind], name)
        losses[f"{kind}/{name}"] = {
            **update(head, f"{source.version}/{kind}/{name}", batch, **options),
            "trajectories": len(batch), "samples": sum(len(t.steps) for t in batch),
        }
    return Candidate(version, model), {
        **summarize(matches), "source": source.version, "version": version,
        "losses": losses, "mean_return": fmean(fsum(m.rewards) for m in matches),
        "optimizer_steps": len(losses) * settings.epochs,
    }


def advance(settings, scenario, fixed, state, *, opponent_schedule):
    return generation_step(
        settings, fixed, state, learn=partial(learn, settings, scenario),
        score=partial(evaluate, scenario), bind=lambda roster: roster.brain,
        schedule_fn=SCHEDULERS[opponent_schedule], fixed_fitness=True,
    )
