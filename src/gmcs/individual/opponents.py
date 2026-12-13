"""Opt-in exact Stage 12 opponent mix, using existing independent trial seed streams."""

import numpy as np

from gmcs.erl.collection import Trial
from gmcs.erl.opponents import Stream, derive


def rule_mix_v1(settings, pool, stream, generation, count):
    """Two rule trials, one current and one history (current until history exists)."""
    return _paired_mix(settings, pool, stream, generation, count, ("fixed/rule",) * 2)


def contact_mix_v1(settings, pool, stream, generation, count):
    """One trial per revision 10 reference, plus one current and one history."""
    names = ("fixed/random_attack", "fixed/pursuit")
    return _paired_mix(settings, pool, stream, generation, count, names)


def _paired_mix(settings, pool, stream, generation, count, fixed):
    if stream not in (Stream.ROLLOUT, Stream.FITNESS):
        raise ValueError("Paired opponent mixes only schedule rollout and fitness")
    if count == 0:
        return ()
    if count != 4:
        raise ValueError("The paired opponent mix requires exactly four trials")
    current = sorted(name for name in pool if name.startswith("current/"))
    history = sorted(name for name in pool if name.startswith("history/"))
    if any(name not in pool for name in fixed) or not current:
        raise ValueError("The paired opponent mix requires its references and a current population")
    rng = np.random.Generator(np.random.PCG64(derive(settings.seed, stream, generation)))
    names = [*fixed,
             current[int(rng.integers(len(current)))],
             (history or current)[int(rng.integers(len(history or current)))]]
    return tuple(
        Trial(derive(settings.seed, stream, generation, i + 1), name)
        for i, name in enumerate(names)
    )
