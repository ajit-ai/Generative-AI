import random

import pytest

from genai_demos.genetic_algorithm import GeneticAlgorithm


def test_fitness_is_fraction_of_matching_genes():
    ga = GeneticAlgorithm("abcd", rng=random.Random(0))
    assert ga.fitness("abcd") == 1.0
    assert ga.fitness("abzz") == pytest.approx(0.5)
    assert ga.fitness("zzzz") == 0.0


def test_seeded_evolution_is_reproducible():
    a = GeneticAlgorithm("hello world", population_size=80,
                         mutation_rate=0.05, rng=random.Random(99)).run(200)
    b = GeneticAlgorithm("hello world", population_size=80,
                         mutation_rate=0.05, rng=random.Random(99)).run(200)
    assert (a.best, a.fitness, a.generations) == (b.best, b.fitness, b.generations)


def test_best_fitness_never_regresses():
    result = GeneticAlgorithm("monotonic", population_size=60,
                              mutation_rate=0.08, rng=random.Random(3)).run(150)
    history = result.history
    assert all(b >= a for a, b in zip(history, history[1:]))
    assert history[-1] == result.fitness


def test_converges_on_short_target():
    result = GeneticAlgorithm("hi", population_size=40,
                              mutation_rate=0.1, elite_size=2,
                              rng=random.Random(11)).run(500)
    assert result.best == "hi"
    assert result.fitness == 1.0
    assert result.history[-1] == 1.0


def test_offspring_stay_within_gene_pool():
    ga = GeneticAlgorithm("abba", population_size=30, mutation_rate=0.3,
                          gene_pool="ab", rng=random.Random(5))
    result = ga.run(100)
    assert set(result.best) <= set("ab")


def test_history_length_matches_generations():
    result = GeneticAlgorithm("xyz", population_size=20,
                              rng=random.Random(1)).run(25)
    assert len(result.history) == result.generations + 1


def test_zero_generations_returns_initial_population():
    result = GeneticAlgorithm("abc", population_size=10,
                              rng=random.Random(2)).run(0)
    assert result.generations == 0
    assert len(result.history) == 1
    assert len(result.best) == 3


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        GeneticAlgorithm("")
    with pytest.raises(ValueError):
        GeneticAlgorithm("ab", population_size=1)
    with pytest.raises(ValueError):
        GeneticAlgorithm("ab", population_size=4, elite_size=4)
    with pytest.raises(ValueError):
        GeneticAlgorithm("ab", mutation_rate=1.5)
    with pytest.raises(ValueError):
        GeneticAlgorithm("ab", tournament_size=1)
    with pytest.raises(ValueError):
        GeneticAlgorithm("ab", gene_pool="")
