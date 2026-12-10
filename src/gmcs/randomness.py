"""Explicit, order-independent NumPy random streams for experiment components."""

import hashlib

import numpy as np


def make_rng(seed: int, stream: str) -> np.random.Generator:
    """Create a fresh PCG64 generator from a seed and stable, nonempty stream name.

    Repeated calls with identical inputs restart the identical sequence. Callers
    own the returned generator and should retain it for the desired stream lifetime.
    Names should encode stable component/scenario/episode IDs, not execution order.
    """
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an integer in [0, 2**64)")
    if not isinstance(stream, str) or not stream.strip() or stream != stream.strip():
        raise ValueError("stream must be a nonempty string without surrounding whitespace")

    digest = hashlib.sha256(stream.encode("utf-8")).digest()
    words = [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 32, 4)]
    sequence = np.random.SeedSequence([seed, *words])
    return np.random.Generator(np.random.PCG64(sequence))
