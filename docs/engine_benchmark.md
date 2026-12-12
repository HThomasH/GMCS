# Headless engine benchmark

From the repository root, install the package in the active Python environment
and run the benchmark:

```text
python -m pip install -e .
python benchmarks/engine.py
```

The default run warms up for 200 ticks and then times five 1,000-tick episodes.
Each episode starts from the same state on a 36 × 36 map with a water border,
a land interior, and 24 units split evenly across two teams. Each team fields
four tanks, four ships, and four drones. Ticks represent 0.25 simulated seconds.
Units have extended health and a 360° field of view to sustain the workload.

The external action generator uses seed 901 to assign a movement phase to
each unit and precompute the action batches. Each unit alternates one-cell
moves toward and away from a paired opposing unit. Between movement proposals,
the generator picks attacks on that opponent, explicit idles, or omitted
actions that the engine treats as idles. The engine seed is 673.

Each timed interval covers the sequential `GameEngine.step()` calls with the
engine's regular in-memory tick log. Engine construction, action generation,
warm-up, and log verification are outside the measurement. The harness
checks that each episode reaches the time limit and that every repeat logs
the same outcome counts. Map generation, policy decisions, rendering, file
I/O, and movement contests are outside this workload.

## Baseline

The initial engine recorded these rates on Windows 11 (build 26300, AMD64)
with an Intel Core i7-9750H at 2.60 GHz (12 logical CPUs), CPython 3.14.0, and
NumPy 2.5.5.

| Repeat | Ticks/s |
| --- | ---: |
| 1 | 696.4 |
| 2 | 757.1 |
| 3 | 916.5 |
| 4 | 807.3 |
| 5 | 798.8 |
| Median | 798.8 |

Each repeat logged 3,000 successful moves, 3,121 hits, 7,297 attacks rejected
on cooldown, and 10,582 idles (5,324 explicit and 5,258 implicit). The measured
range was 696.4–916.5 ticks/s. An earlier run of the same timed loop on the
same machine reached a median of 961.7 ticks/s, so comparisons should rerun
both versions under the same conditions.
