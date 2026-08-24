"""Demo: evolve random text toward a target with a genetic algorithm."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genai_demos.genetic_algorithm import GeneticAlgorithm

TARGET = "genetic algorithms rock"


def main() -> None:
    ga = GeneticAlgorithm(
        TARGET,
        population_size=300,
        mutation_rate=0.03,
        crossover_rate=0.9,
        elite_size=3,
        rng=random.Random(2026),
    )
    result = ga.run(max_generations=2000)

    print(f"target : '{TARGET}'")
    for generation in range(0, len(result.history), max(1, len(result.history) // 8)):
        fitness = result.history[generation]
        bar = "#" * int(fitness * 40)
        print(f"gen {generation:>4}  fitness {fitness:.3f} |{bar:<40}|")
    print()
    print(f"best   : '{result.best}'")
    print(f"fitness: {result.fitness:.3f} after {result.generations} generations")


if __name__ == "__main__":
    main()
