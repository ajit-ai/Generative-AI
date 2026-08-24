"""Genetic algorithm evolving strings toward a target text.

Algorithm (Holland 1975; Goldberg 1989)
---------------------------------------
1. Initialise ``population_size`` random genomes (strings drawn from
   ``gene_pool``, each as long as the target).
2. Fitness = fraction of positions matching the target (1.0 = perfect).
3. Each generation:
   a. copy the ``elite_size`` best genomes unchanged (elitism);
   b. pick parents via tournament selection (best of
      ``tournament_size`` random individuals);
   c. breed a child with single-point crossover applied with
      probability ``crossover_rate``;
   d. mutate every gene independently with probability ``mutation_rate``
      by replacing it with a uniformly random gene.
4. Stop when a perfect genome is found or ``max_generations`` elapsed.

Selection pressure plus crossover combine useful building blocks,
mutation preserves diversity, and elitism guarantees the best fitness
never regresses across generations.

Complexity per generation: O(population_size * target_length).
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass, field

DEFAULT_GENE_POOL = string.ascii_lowercase + " "


@dataclass
class EvolutionResult:
    best: str
    fitness: float
    generations: int
    history: list[float] = field(default_factory=list)


class GeneticAlgorithm:
    """Steady generational GA with elitism for toy string evolution."""

    def __init__(self, target: str, population_size: int = 200,
                 mutation_rate: float = 0.02, crossover_rate: float = 0.9,
                 elite_size: int = 2, tournament_size: int = 3,
                 gene_pool: str = DEFAULT_GENE_POOL,
                 rng: random.Random | None = None):
        if not target:
            raise ValueError("target must be non-empty")
        if population_size < 2:
            raise ValueError("population_size must be >= 2")
        if not 0 <= elite_size < population_size:
            raise ValueError("elite_size must be in [0, population_size)")
        if tournament_size < 2:
            raise ValueError("tournament_size must be >= 2")
        if not 0 <= mutation_rate <= 1:
            raise ValueError("mutation_rate must be in [0, 1]")
        if not 0 <= crossover_rate <= 1:
            raise ValueError("crossover_rate must be in [0, 1]")
        if not gene_pool:
            raise ValueError("gene_pool must be non-empty")

        self.target = target
        self.length = len(target)
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elite_size = elite_size
        self.tournament_size = tournament_size
        self.gene_pool = gene_pool
        self.rng = rng if rng is not None else random.Random()

    def fitness(self, genome: str) -> float:
        """Fraction of genes matching the target (1.0 = perfect)."""
        matches = sum(1 for a, b in zip(genome, self.target) if a == b)
        return matches / self.length

    def _random_genome(self) -> str:
        return "".join(
            self.rng.choice(self.gene_pool) for _ in range(self.length)
        )

    def _tournament(self, population, fitnesses) -> str:
        contenders = [
            self.rng.randrange(len(population))
            for _ in range(self.tournament_size)
        ]
        winner = max(contenders, key=lambda i: fitnesses[i])
        return population[winner]

    def _crossover(self, parent_a: str, parent_b: str) -> str:
        if self.length == 1 or self.rng.random() >= self.crossover_rate:
            return parent_a
        point = self.rng.randint(1, self.length - 1)
        return parent_a[:point] + parent_b[point:]

    def _mutate(self, genome: str) -> str:
        return "".join(
            gene
            if self.rng.random() >= self.mutation_rate
            else self.rng.choice(self.gene_pool)
            for gene in genome
        )

    def run(self, max_generations: int = 1000) -> EvolutionResult:
        if max_generations < 0:
            raise ValueError("max_generations must be >= 0")

        population = [self._random_genome() for _ in range(self.population_size)]
        fitnesses = [self.fitness(g) for g in population]
        best_index = max(range(len(population)), key=lambda i: fitnesses[i])
        best_genome = population[best_index]
        best_fitness = fitnesses[best_index]
        history = [best_fitness]

        for _ in range(max_generations):
            if best_fitness >= 1.0:
                break
            order = sorted(range(len(population)), key=lambda i: fitnesses[i],
                           reverse=True)
            next_population = [population[i] for i in order[: self.elite_size]]
            while len(next_population) < self.population_size:
                parent_a = self._tournament(population, fitnesses)
                parent_b = self._tournament(population, fitnesses)
                child = self._mutate(self._crossover(parent_a, parent_b))
                next_population.append(child)

            population = next_population
            fitnesses = [self.fitness(g) for g in population]
            gen_best_index = max(range(len(population)), key=lambda i: fitnesses[i])
            if fitnesses[gen_best_index] > best_fitness:
                best_fitness = fitnesses[gen_best_index]
                best_genome = population[gen_best_index]
            history.append(best_fitness)

        return EvolutionResult(
            best=best_genome,
            fitness=best_fitness,
            generations=len(history) - 1,
            history=history,
        )
