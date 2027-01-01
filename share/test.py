"""Check that the simulator gives the expected scores on this machine, and time it."""
import time
from pathlib import Path

import torch

from gmcs.erl.collection import Trial
from gmcs.erl.opponents import Stream, derive
from gmcs.erl.population import Candidate
from gmcs.individual.experiment import load, opponents, trained_opponent
from gmcs.individual.matches import collect

EXPECTED = [1.25, 3.114583]
torch.set_num_threads(1)
experiment = load(Path("configs/campaign16_independent.yaml"))
pool = opponents(experiment)
rules = next(name for name in pool if "tactical" in name)
start, scores = time.perf_counter(), []
for name in ("pilot16_horizon_centralized-911", "pilot16_rules_independent-911"):
    path = Path(f"runs/pilot16-rules/{name}/generation-720.pt")
    network = Candidate("network", trained_opponent(experiment, path).__self__)
    trials = [Trial(derive(1000, Stream.DEMONSTRATION, 1, i), rules) for i in range(16)]
    scores.append(round(sum(m.score for m in collect(
        experiment.scenario, network, "validation", trials, pool, 1)), 6))
print("scores", scores, "expected", EXPECTED, "seconds", round(time.perf_counter() - start, 2))
raise SystemExit(scores != EXPECTED)
