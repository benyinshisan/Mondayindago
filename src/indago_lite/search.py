"""Failure-search strategies: random, sampling, hill climbing and genetic algorithm.

The implementations follow the search operators described by Biagiola & Tonella
(2024).  A configurable *surrogate-evaluation budget* replaces the wall-clock
budget so that all techniques receive the same computational allowance and runs
are reproducible on a laptop.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .env import ConfigSpace
from .surrogate import saliency


class Surrogate(Protocol):
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...

    def saliency(self, x: np.ndarray) -> np.ndarray: ...


class TorchSurrogate:
    def __init__(self, model: Any):
        self.model = model

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        from .surrogate import predict_proba

        return predict_proba(self.model, np.atleast_2d(X))

    def saliency(self, x: np.ndarray) -> np.ndarray:
        return saliency(self.model, x)


@dataclass
class SearchResult:
    config: np.ndarray
    predicted_failure: float
    evaluations: int


@dataclass
class SearchStats:
    name: str
    evaluations: int = 0
    generated: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "evaluations": self.evaluations, "generated": self.generated}


class BaseGenerator:
    name = "base"

    def __init__(
        self,
        config_space: ConfigSpace,
        surrogate: Surrogate | None,
        max_evals: int = 2_500,
        seed_configs: Sequence[np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config_space = config_space
        self.surrogate = surrogate
        self.max_evals = max_evals
        self.seed_configs = list(seed_configs or [])
        self.rng = rng or np.random.default_rng()
        self.stats = SearchStats(name=self.name)

    # ------------------------------------------------------------- utilities
    def _random_config(self) -> np.ndarray:
        return self.config_space.sample(1, rng=self.rng)[0]

    def _seed(self) -> np.ndarray:
        if self.seed_configs:
            return np.asarray(self.seed_configs[self.rng.integers(len(self.seed_configs))], dtype=np.float64)
        return self._random_config()

    def _fitness(self, configs: np.ndarray) -> np.ndarray:
        assert self.surrogate is not None
        configs = np.atleast_2d(configs)
        self.stats.evaluations += len(configs)
        return self.surrogate.predict_proba(self.config_space.normalize(configs))

    def _mutate_random(self, config: np.ndarray) -> np.ndarray:
        child = config.copy()
        idx = int(self.rng.integers(self.config_space.dim))
        child[idx] = self.rng.uniform(self.config_space.low[idx], self.config_space.high[idx])
        return self.config_space.clip(child)

    def _mutate_saliency(self, config: np.ndarray) -> np.ndarray:
        assert self.surrogate is not None
        gradient = self.surrogate.saliency(self.config_space.normalize(config))
        idx = int(np.argmax(np.abs(gradient)))
        child = config.copy()
        if gradient[idx] > 0:
            child[idx] = self.rng.uniform(config[idx], self.config_space.high[idx])
        elif gradient[idx] < 0:
            child[idx] = self.rng.uniform(self.config_space.low[idx], config[idx])
        else:
            child[idx] = self.rng.uniform(self.config_space.low[idx], self.config_space.high[idx])
        return self.config_space.clip(child)

    def mutate(self, config: np.ndarray, strategy: str) -> np.ndarray:
        if strategy == "saliency":
            return self._mutate_saliency(config)
        return self._mutate_random(config)

    def generate(self, n: int) -> list[SearchResult]:
        raise NotImplementedError


class RandomGenerator(BaseGenerator):
    name = "random"

    def generate(self, n: int) -> list[SearchResult]:
        results = []
        for _ in range(n):
            config = self._random_config()
            results.append(SearchResult(config=config, predicted_failure=float("nan"), evaluations=0))
            self.stats.generated += 1
        return results


class SamplingGenerator(BaseGenerator):
    name = "sampling"

    def __init__(self, *args: Any, sample_size: int = 1_000, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.sample_size = sample_size

    def generate(self, n: int) -> list[SearchResult]:
        results = []
        for _ in range(n):
            candidates = self.config_space.sample(self.sample_size, rng=self.rng)
            fitness = self._fitness(candidates)
            best = int(np.argmax(fitness))
            results.append(
                SearchResult(
                    config=candidates[best],
                    predicted_failure=float(fitness[best]),
                    evaluations=self.sample_size,
                )
            )
            self.stats.generated += 1
        return results


class HillClimbingGenerator(BaseGenerator):
    def __init__(self, *args: Any, mutation: str = "random", neighborhood_size: int = 50, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.mutation = mutation
        self.neighborhood_size = neighborhood_size
        self.name = f"hc_{'saliency' if mutation == 'saliency' else 'random'}"

    def generate(self, n: int) -> list[SearchResult]:
        results = []
        for _ in range(n):
            start_evals = self.stats.evaluations
            current = self._seed()
            current_fitness = float(self._fitness(current)[0])
            best_config, best_fitness = current, current_fitness
            while self.stats.evaluations - start_evals < self.max_evals:
                neighbors = np.asarray(
                    [self.mutate(current, self.mutation) for _ in range(self.neighborhood_size)]
                )
                fitness = self._fitness(neighbors)
                idx = int(np.argmax(fitness))
                current, current_fitness = neighbors[idx], float(fitness[idx])
                if current_fitness > best_fitness:
                    best_config, best_fitness = current, current_fitness
            results.append(
                SearchResult(
                    config=best_config,
                    predicted_failure=best_fitness,
                    evaluations=self.stats.evaluations - start_evals,
                )
            )
            self.stats.generated += 1
        return results


class GeneticGenerator(BaseGenerator):
    def __init__(
        self,
        *args: Any,
        mutation: str = "random",
        population_size: int = 50,
        crossover_rate: float = 0.75,
        elitism: float = 0.05,
        reseed_every: int = 5,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.mutation = mutation
        self.population_size = population_size
        self.crossover_rate = crossover_rate
        self.elitism = max(1, int(population_size * elitism))
        self.reseed_every = reseed_every
        self.name = f"ga_{'saliency' if mutation == 'saliency' else 'random'}"

    def _initial_population(self) -> np.ndarray:
        population = []
        for i in range(self.population_size):
            if i < len(self.seed_configs):
                population.append(np.asarray(self.seed_configs[i], dtype=np.float64))
            elif self.seed_configs and self.rng.random() < 0.5:
                population.append(np.asarray(self.seed_configs[self.rng.integers(len(self.seed_configs))]))
            else:
                population.append(self._random_config())
        return np.asarray(population)

    def _crossover(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.config_space.dim == 1:
            mid = self.config_space.clip(0.5 * (a + b))
            return mid, mid.copy()
        cut = int(self.rng.integers(1, self.config_space.dim))
        c1 = np.concatenate([a[:cut], b[cut:]])
        c2 = np.concatenate([b[:cut], a[cut:]])
        return self.config_space.clip(c1), self.config_space.clip(c2)

    def _tournament(self, population: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        idx = self.rng.integers(len(population), size=3)
        return population[idx[int(np.argmax(fitness[idx]))]]

    def generate(self, n: int) -> list[SearchResult]:
        results = []
        for _ in range(n):
            start_evals = self.stats.evaluations
            population = self._initial_population()
            fitness = self._fitness(population)
            generation = 0
            while self.stats.evaluations - start_evals < self.max_evals:
                order = np.argsort(fitness)[::-1]
                new_population = [population[i] for i in order[: self.elitism]]
                while len(new_population) < self.population_size:
                    parent1 = self._tournament(population, fitness)
                    parent2 = self._tournament(population, fitness)
                    if self.rng.random() < self.crossover_rate:
                        child1, child2 = self._crossover(parent1, parent2)
                    else:
                        child1, child2 = parent1.copy(), parent2.copy()
                    new_population.append(self.mutate(child1, self.mutation))
                    if len(new_population) < self.population_size:
                        new_population.append(self.mutate(child2, self.mutation))
                population = np.asarray(new_population[: self.population_size])
                fitness = self._fitness(population)
                generation += 1
                if generation % self.reseed_every == 0:
                    # Replace the worst individuals to avoid stagnation.
                    worst = np.argsort(fitness)[: self.elitism]
                    for idx in worst:
                        if self.seed_configs and self.rng.random() < 0.5:
                            population[idx] = np.asarray(
                                self.seed_configs[self.rng.integers(len(self.seed_configs))]
                            )
                        else:
                            population[idx] = self._random_config()
                    fitness = self._fitness(population)
            best = int(np.argmax(fitness))
            results.append(
                SearchResult(
                    config=population[best],
                    predicted_failure=float(fitness[best]),
                    evaluations=self.stats.evaluations - start_evals,
                )
            )
            self.stats.generated += 1
        return results


class ArchiveRepulsiveHillClimbingGenerator(HillClimbingGenerator):
    """Hill climbing with stagnation restarts and archive repulsion in normalized space."""

    def __init__(
        self,
        *args: Any,
        mutation: str = "saliency",
        neighborhood_size: int = 50,
        patience: int = 8,
        min_archive_dist: float = 0.15,
        repulsion_weight: float = 0.25,
        external_archive: Sequence[np.ndarray] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, mutation=mutation, neighborhood_size=neighborhood_size, **kwargs)
        self.patience = max(1, int(patience))
        self.min_archive_dist = float(min_archive_dist)
        self.repulsion_weight = float(repulsion_weight)
        self.archive_norm: list[np.ndarray] = [
            np.asarray(self.config_space.normalize(c), dtype=np.float64)
            for c in (external_archive or [])
        ]
        self.name = f"hc_archive_{'saliency' if mutation == 'saliency' else 'random'}"

    def _repulsion_penalty(self, configs: np.ndarray) -> np.ndarray:
        configs = np.atleast_2d(configs)
        if not self.archive_norm or self.repulsion_weight <= 0.0 or self.min_archive_dist <= 0.0:
            return np.zeros(len(configs), dtype=np.float64)
        normed = np.asarray(self.config_space.normalize(configs), dtype=np.float64)
        archive = np.asarray(self.archive_norm, dtype=np.float64)
        dists = np.linalg.norm(normed[:, None, :] - archive[None, :, :], axis=-1)
        min_dist = dists.min(axis=1)
        return self.repulsion_weight * np.maximum(0.0, 1.0 - min_dist / self.min_archive_dist)

    def _penalized_fitness(self, configs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw = np.asarray(self._fitness(configs), dtype=np.float64)
        penalized = raw - self._repulsion_penalty(np.atleast_2d(configs))
        return raw, penalized

    def _restart_seed(self) -> np.ndarray:
        if self.seed_configs and self.rng.random() < 0.7:
            return self._seed()
        return self._random_config()

    def generate(self, n: int) -> list[SearchResult]:
        results = []
        for _ in range(n):
            start_evals = self.stats.evaluations
            current = self._seed()
            raw0, pen0 = self._penalized_fitness(current)
            current_pen = float(pen0[0])
            best_config = current.copy()
            best_raw = float(raw0[0])
            best_pen = current_pen
            stale_steps = 0

            while self.stats.evaluations - start_evals < self.max_evals:
                neighbors = np.asarray(
                    [self.mutate(current, self.mutation) for _ in range(self.neighborhood_size)]
                )
                raw_fit, pen_fit = self._penalized_fitness(neighbors)
                idx = int(np.argmax(pen_fit))
                cand_pen = float(pen_fit[idx])
                if cand_pen > current_pen + 1e-9:
                    current, current_pen = neighbors[idx], cand_pen
                    stale_steps = 0
                    if cand_pen > best_pen:
                        best_config = current.copy()
                        best_raw = float(raw_fit[idx])
                        best_pen = cand_pen
                else:
                    stale_steps += 1
                    if stale_steps >= self.patience:
                        current = self._restart_seed()
                        raw_r, pen_r = self._penalized_fitness(current)
                        current_pen = float(pen_r[0])
                        stale_steps = 0
                        if current_pen > best_pen:
                            best_config = current.copy()
                            best_raw = float(raw_r[0])
                            best_pen = current_pen

            self.archive_norm.append(np.asarray(self.config_space.normalize(best_config), dtype=np.float64))
            results.append(
                SearchResult(
                    config=best_config,
                    predicted_failure=best_raw,
                    evaluations=self.stats.evaluations - start_evals,
                )
            )
            self.stats.generated += 1
        return results


def make_generator(
    technique: str,
    config_space: ConfigSpace,
    surrogate: Surrogate | None,
    seed_configs: Sequence[np.ndarray] | None,
    rng: np.random.Generator,
    max_evals: int = 2_500,
    sample_size: int = 1_000,
) -> BaseGenerator:
    common = {
        "config_space": config_space,
        "surrogate": surrogate,
        "max_evals": max_evals,
        "seed_configs": seed_configs,
        "rng": rng,
    }
    if technique == "random":
        return RandomGenerator(**common)
    if technique == "sampling":
        return SamplingGenerator(sample_size=sample_size, **common)
    if technique in {"hc_archive_saliency", "hc_archive_random", "hc_safety_archive"}:
        mutation = "saliency" if ("saliency" in technique or "safety" in technique) else "random"
        return ArchiveRepulsiveHillClimbingGenerator(mutation=mutation, **common)
    if technique.startswith("hc_"):
        mutation = "saliency" if "saliency" in technique else "random"
        return HillClimbingGenerator(mutation=mutation, **common)
    if technique.startswith("ga_"):
        mutation = "saliency" if "saliency" in technique else "random"
        return GeneticGenerator(mutation=mutation, **common)
    raise ValueError(f"Unknown technique: {technique}")
