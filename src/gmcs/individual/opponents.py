"""Opt-in exact Stage 12 opponent mix, using existing independent trial seed streams."""

import numpy as np

from gmcs.erl.collection import Trial
from gmcs.erl.opponents import Stream, derive, held_out

_CONTACT_REFERENCES = ("fixed/random_attack", "fixed/pursuit")


def rule_mix_v1(settings, pool, stream, generation, count):
    """Two rule trials, one current and one history (current until history exists)."""
    return _paired_mix(settings, pool, stream, generation, count, ("fixed/rule",) * 2)


def contact_mix_v1(settings, pool, stream, generation, count):
    """One trial per revision 10 reference, plus one current and one history."""
    return _paired_mix(settings, pool, stream, generation, count, _CONTACT_REFERENCES)


def contact_mix_v2(settings, pool, stream, generation, count):
    """Keep mixed rollouts and reuse a balanced reference-only fitness panel."""
    if stream is Stream.ROLLOUT:
        return contact_mix_v1(settings, pool, stream, generation, count)
    if stream is not Stream.FITNESS or count != 4 or any(
        name not in pool for name in _CONTACT_REFERENCES
    ):
        raise ValueError("Fixed reference fitness requires four trials and both references")
    fixed = {name: pool[name] for name in _CONTACT_REFERENCES}
    return held_out(settings.seed, fixed, stream, count)


def contact_mix_v3(settings, pool, stream, generation, count):
    """Repeat the contact mix in blocks of four rollouts. Fitness matches version 2."""
    if stream is not Stream.ROLLOUT:
        return contact_mix_v2(settings, pool, stream, generation, count)
    return _paired_mix(
        settings, pool, stream, generation, count, _CONTACT_REFERENCES, blocks=count // 4,
    )


def tactical_mix_v1(settings, pool, stream, generation, count):
    """Blocks of two tactical, one current and one history rollout. Fitness is tactical."""
    name = "fixed/tactical"
    if stream is Stream.ROLLOUT:
        return _paired_mix(settings, pool, stream, generation, count, (name,) * 2,
                           blocks=count // 4)
    if stream is not Stream.FITNESS or name not in pool:
        raise ValueError("The tactical mix requires its reference opponent")
    return held_out(settings.seed, {name: pool[name]}, stream, count)


def varied_mix_v1(settings, pool, stream, generation, count):
    """Two tactical and two pursuit trials per block, plus the shared varied opponents."""
    return _varied_mix(settings, pool, stream, generation, count,
                       ("fixed/tactical", "fixed/pursuit") * 2)


def varied_mix_v2(settings, pool, stream, generation, count):
    """Two squad, one tactical and one pursuit trial, plus the shared varied opponents."""
    return _varied_mix(settings, pool, stream, generation, count,
                       ("fixed/squad", "fixed/squad", "fixed/tactical", "fixed/pursuit"))


def _varied_mix(settings, pool, stream, generation, count, scripted):
    """Mix scripted, frozen, current and past opponents in blocks of eight rollouts.

    Each block has four scripted trials, two frozen networks, one current and one
    history trial. Frozen networks take turns. Fitness covers every fixed opponent.
    """
    fixed = {name: item for name, item in pool.items() if name.startswith("fixed/")}
    frozen = sorted(set(fixed) - set(scripted))
    if any(name not in pool for name in scripted) or not frozen:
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
        names.extend((*scripted,
                      frozen[turn % len(frozen)], frozen[(turn + 1) % len(frozen)],
                      current[int(rng.integers(len(current)))],
                      history[int(rng.integers(len(history)))]))
    return tuple(
        Trial(derive(settings.seed, stream, generation, i + 1), name)
        for i, name in enumerate(names)
    )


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
