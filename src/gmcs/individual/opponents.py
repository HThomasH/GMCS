"""Fixed mixes of training opponents, using the independent trial seed streams."""

import numpy as np

from gmcs.erl.collection import Trial
from gmcs.erl.opponents import Stream, derive, held_out

_SQUAD_REFERENCES = ("fixed/squad", "fixed/squad", "fixed/tactical", "fixed/pursuit")
_PURSUIT_REFERENCES = ("fixed/squad", "fixed/tactical", "fixed/pursuit", "fixed/pursuit")


def tactical_mix_v1(settings, pool, stream, generation, count):
    """Blocks of two tactical, one current and one history rollout. Fitness is tactical."""
    name = "fixed/tactical"
    if stream is Stream.ROLLOUT:
        return _paired_mix(settings, pool, stream, generation, count, (name,) * 2,
                           blocks=count // 4)
    if stream is not Stream.FITNESS or name not in pool:
        raise ValueError("The tactical mix requires its reference opponent")
    return held_out(settings.seed, {name: pool[name]}, stream, count)


def varied_mix_v2(settings, pool, stream, generation, count, references=_SQUAD_REFERENCES):
    """Mix scripted, frozen, current and past opponents in blocks of eight rollouts.

    Each block has two squad, one tactical and one pursuit trial, two frozen networks,
    one current and one history trial. Frozen networks take turns. Fitness covers every
    fixed opponent.
    """
    fixed = {name: item for name, item in pool.items() if name.startswith("fixed/")}
    frozen = sorted(set(fixed) - set(references))
    if any(name not in pool for name in references) or not frozen:
        raise ValueError("The varied mix requires its scripted opponents and a frozen network")
    if stream is Stream.FITNESS:
        return held_out(settings.seed, fixed, stream, count)
    if stream is not Stream.ROLLOUT:
        raise ValueError("The varied mix only schedules rollout and fitness")
    if count == 0:
        return ()
    if count % 8:
        raise ValueError("The varied mix requires exactly eight trials per block")
    rng = np.random.Generator(np.random.PCG64(derive(settings.seed, stream, generation)))
    current = sorted(name for name in pool if name.startswith("current/"))
    history = sorted(name for name in pool if name.startswith("history/")) or current
    names = []
    for block in range(count // 8):
        turn = 2 * (block + generation * (count // 8))
        names.extend((*references,
                      frozen[turn % len(frozen)], frozen[(turn + 1) % len(frozen)],
                      current[int(rng.integers(len(current)))],
                      history[int(rng.integers(len(history)))]))
    return tuple(
        Trial(derive(settings.seed, stream, generation, i + 1), name)
        for i, name in enumerate(names)
    )


def varied_mix_v3(settings, pool, stream, generation, count):
    """The varied mix with one squad and two pursuit trials in each block."""
    return varied_mix_v2(settings, pool, stream, generation, count, _PURSUIT_REFERENCES)


def best_rules_v1(settings, pool, stream, generation, count):
    """Only the two strongest scripted policies, one game each in turn."""
    names = ("fixed/squad", "fixed/tactical")
    if any(name not in pool for name in names):
        raise ValueError("Training against the best rules requires the squad and tactical policies")
    if stream is Stream.FITNESS:
        return held_out(settings.seed, {name: pool[name] for name in names}, stream, count)
    if stream is not Stream.ROLLOUT:
        raise ValueError("The best rules only schedule rollout and fitness")
    return tuple(Trial(derive(settings.seed, stream, generation, i + 1), names[i % 2])
                 for i in range(count))


def best_opponents_v1(settings, pool, stream, generation, count):
    """The two strongest scripted policies in half of the games, frozen networks in the others.

    Squad and tactical alternate, and frozen networks take turns.
    """
    rules = ("fixed/squad", "fixed/tactical")
    frozen = sorted(name for name in pool if name.startswith("fixed/")
                    and name not in (*rules, "fixed/pursuit"))
    if any(name not in pool for name in rules) or not frozen:
        raise ValueError("The best opponents require squad, tactical and a frozen network")
    if stream is Stream.FITNESS:
        return held_out(settings.seed, {name: pool[name] for name in (*rules, *frozen)},
                        stream, count)
    if stream is not Stream.ROLLOUT:
        raise ValueError("The best opponents only schedule rollout and fitness")
    if count % 4:
        raise ValueError("The best opponents require rollout trials in multiples of 4")
    names, half = [], count // 2
    for i in range(half):
        names += rules[i % 2], frozen[(generation * half + i) % len(frozen)]
    return tuple(Trial(derive(settings.seed, stream, generation, i + 1), name)
                 for i, name in enumerate(names))


def _paired_mix(settings, pool, stream, generation, count, fixed, blocks=1):
    if stream not in (Stream.ROLLOUT, Stream.FITNESS):
        raise ValueError("Paired opponent mixes only schedule rollout and fitness")
    if count == 0:
        return ()
    if count != 4 * blocks:
        raise ValueError("The paired opponent mix requires exactly four trials per block")
    current = sorted(name for name in pool if name.startswith("current/"))
    history = sorted(name for name in pool if name.startswith("history/"))
    if any(name not in pool for name in fixed) or not current:
        raise ValueError("The paired opponent mix requires its references and a current population")
    rng = np.random.Generator(np.random.PCG64(derive(settings.seed, stream, generation)))
    names = []
    for _ in range(blocks):
        names.extend((*fixed,
                      current[int(rng.integers(len(current)))],
                      (history or current)[int(rng.integers(len(history or current)))]))
    return tuple(
        Trial(derive(settings.seed, stream, generation, i + 1), name)
        for i, name in enumerate(names)
    )
