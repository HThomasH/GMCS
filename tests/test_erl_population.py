import pytest

torch = pytest.importorskip("torch")

from gmcs.erl.evolution import breed  # noqa: E402
from gmcs.erl.population import initialize, rank  # noqa: E402


def test_initialize_is_repeatable_and_rank_breaks_ties_by_version():
    rng_state = torch.random.get_rng_state()
    population = initialize(3, 5, 2, 8, 41, "cpu")
    repeated = initialize(3, 5, 2, 8, 41, "cpu")
    fingerprints = [candidate.model.fingerprint() for candidate in population]
    assert [candidate.version for candidate in population] == ["init-0", "init-1", "init-2"]
    assert fingerprints == [candidate.model.fingerprint() for candidate in repeated]
    assert len(set(fingerprints)) == len(population)
    assert torch.equal(rng_state, torch.random.get_rng_state())

    scores = {"init-0": 0.1, "init-1": 0.1, "init-2": 1.0}
    assert rank(population[::-1], scores) == (population[2], population[0], population[1])


@pytest.mark.parametrize(
    "scores",
    [
        {"init-0": 0.0},
        {"init-0": 0.0, "init-1": 1.0, "unknown": 2.0},
        {"init-0": 0.0, "init-1": float("nan")},
    ],
)
def test_rank_rejects_missing_extra_and_nonfinite_fitness(scores):
    with pytest.raises(ValueError, match="Fitness"):
        rank(initialize(2, 5, 2, 8, 41, "cpu"), scores)


def test_breed_keeps_elites_and_repeats_masked_mutations():
    population = initialize(4, 5, 2, 8, 22, "cpu")
    original = [candidate.model.fingerprint() for candidate in population]
    rng_state = torch.random.get_rng_state()
    settings = dict(generation=2, elite_count=1, mutation_rate=0.5, mutation_std=0.2, seed=7)
    offspring = breed(population, **settings)
    repeated = breed(population, **settings)

    assert offspring[0] is population[0]
    assert [candidate.version for candidate in offspring[1:]] == [
        "gen-2-0", "gen-2-1", "gen-2-2",
    ]
    fingerprints = [candidate.model.fingerprint() for candidate in offspring]
    assert fingerprints == [candidate.model.fingerprint() for candidate in repeated]
    assert len(set(fingerprints)) == len(offspring)
    assert original == [candidate.model.fingerprint() for candidate in population]
    assert torch.equal(rng_state, torch.random.get_rng_state())

    parent_params = population[0].model.parameters()
    child_params = offspring[1].model.parameters()
    equality = torch.cat([
        (parent == child).flatten()
        for parent, child in zip(parent_params, child_params, strict=True)
    ])
    assert equality.any() and not equality.all()


@pytest.mark.parametrize(("mutation_rate", "mutation_std"), [(0.0, 0.5), (1.0, 0.0)])
def test_breed_without_effective_mutation_creates_independent_elite_copies(
    mutation_rate, mutation_std,
):
    population = initialize(4, 5, 2, 8, 41, "cpu")
    offspring = breed(
        population,
        generation=1,
        elite_count=2,
        mutation_rate=mutation_rate,
        mutation_std=mutation_std,
        seed=3,
    )
    assert offspring[:2] == population[:2]
    elite_fingerprints = {candidate.model.fingerprint() for candidate in population[:2]}
    assert all(candidate.model.fingerprint() in elite_fingerprints for candidate in offspring[2:])

    originals = [candidate.model.fingerprint() for candidate in (*population, offspring[3])]
    with torch.no_grad():
        next(offspring[2].model.parameters()).add_(1)
    assert originals == [
        candidate.model.fingerprint() for candidate in (*population, offspring[3])
    ]
