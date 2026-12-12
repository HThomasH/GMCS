"""Opt-in exact Stage 12 opponent mix, using existing independent trial seed streams."""

import numpy as np

from gmcs.erl.collection import Trial
from gmcs.erl.opponents import Stream, derive


def rule_mix_v1(settings, pool, stream, generation, count):
    """Two rule trials, one current and one history (current until history exists)."""
    if stream not in (Stream.ROLLOUT, Stream.FITNESS):
        raise ValueError("rule_mix_v1 only schedules rollout and fitness")
    if count == 0:
        return ()
    if count != 4:
        raise ValueError("rule_mix_v1 requires exactly four trials")
    current = sorted(name for name in pool if name.startswith("current/"))
    history = sorted(name for name in pool if name.startswith("history/"))
    if "fixed/rule" not in pool or not current:
        raise ValueError("rule_mix_v1 requires fixed/rule and a current population")
    rng = np.random.Generator(np.random.PCG64(derive(settings.seed, stream, generation)))
    names = ["fixed/rule", "fixed/rule",
             current[int(rng.integers(len(current)))],
             (history or current)[int(rng.integers(len(history or current)))]]
    return tuple(
        Trial(derive(settings.seed, stream, generation, i + 1), name)
        for i, name in enumerate(names)
    )
