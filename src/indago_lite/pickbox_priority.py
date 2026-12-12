"""Prioritize a PickBox batch before simulation using previously paid labels."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import mean

# Widths of pick_box_space("envelope"), with half a turn for periodic distance.
WIDTHS = (0.18, 0.28, math.pi, 0.12, 0.16, 0.40)


def squared_deltas(x, y):
    delta = [abs(a - b) for a, b in zip(x, y, strict=True)]
    delta[2] = abs(math.remainder(delta[2], math.tau))
    return tuple((d / w) ** 2 for d, w in zip(delta, WIDTHS, strict=True))


def features(x):
    """Represent box rotation without a discontinuity at ±pi."""
    return (x[0] / 0.18, x[1] / 0.28, math.cos(x[2]) / 2, math.sin(x[2]) / 2,
            x[3] / 0.12, x[4] / 0.16, x[5] / 0.40)


def relevance(vectors, observed):
    """Estimate univariate squared correlations to the severe-outcome indicator."""
    n = len(observed)
    positives = sum(observed.values())
    if positives in (0, n):
        return (1.0,) * 6
    p = positives / n
    centered = [label - p for label in observed.values()]
    yy = n * p * (1 - p)

    def r2(column):
        avg = sum(column) / n
        residuals = [x - avg for x in column]
        xx = sum(x * x for x in residuals)
        if xx <= 1e-20:
            return 0.0
        xy = sum(x * y for x, y in zip(residuals, centered, strict=True))
        return xy * xy / (xx * yy)

    r = [r2(col) for col in zip(*(vectors[i] for i in observed), strict=True)]
    return tuple(1 + n * x for x in (*r[:2], (r[2] + r[3]) / 2, *r[4:]))


@dataclass(frozen=True)
class Rule:
    kind: str = "knn"
    weighted: bool = False
    diverse: bool = False
    feedback: bool = True


class PickBoxPool:
    """Cache label-free geometry. No outcome or trajectory fields are accepted."""

    def __init__(self, configs: Sequence[Sequence[float]], scores: Sequence[float]):
        if len(configs) != len(scores) or not configs:
            raise ValueError("Expected one score per configuration")
        if not all(math.isfinite(s) for s in scores):
            raise ValueError("Scores must be finite")
        if any(len(x) != 6 or not all(map(math.isfinite, x)) for x in configs):
            raise ValueError("Expected six finite coordinates")
        self.scores = tuple(scores)
        self.vectors = [features(x) for x in configs]
        self.parts = [[squared_deltas(x, y) for y in configs] for x in configs]
        self.dist = [[sum(d) for d in row] for row in self.parts]

    def _votes(self, batch, observed, weighted):
        if weighted:
            a, b, c, d, e, f = relevance(self.vectors, observed)
            def metric(v):
                return a*v[0] + b*v[1] + c*v[2] + d*v[3] + e*v[4] + f*v[5]
        history = sorted(observed)
        votes = {}
        for i in batch:
            if weighted:
                parts = self.parts[i]
                nearest = sorted(history, key=lambda j: metric(parts[j]))[:5]
            else:
                nearest = sorted(history, key=self.dist[i].__getitem__)[:5]
            votes[i] = sum(observed[j] for j in nearest)
        return votes

    def _centroid_scores(self, batch, observed):
        if len(set(observed.values())) < 2:
            return dict.fromkeys(batch, 0)
        centers = []
        for label in (0, 1):
            points = [self.vectors[i] for i, y in observed.items() if y == label]
            centers.append(tuple(map(mean, zip(*points, strict=True))))
        return {i: math.dist(self.vectors[i], centers[0]) - math.dist(self.vectors[i], centers[1])
                for i in batch}

    def select(self, batch: Sequence[int], count: int, observed: Mapping[int, int],
               tested: Sequence[int], rule: Rule) -> list[int]:
        """Return indices. A caller reveals the entire selected batch only after this call.

        The caller supplies warm-only labels for a static rule, or all paid labels
        for feedback. Tested inputs (including those without labels) define novelty.
        """
        if len(set(batch)) != len(batch) or not 0 < count <= len(batch):
            raise ValueError("Expected a valid budget and distinct candidates")
        if set(batch).intersection(tested) or not set(observed).issubset(tested):
            raise ValueError("Only already tested inputs can provide labels")
        if any(i < 0 or i >= len(self.scores) for i in (*batch, *tested)):
            raise ValueError("Index outside the candidate pool")
        if not all(y in (0, 1) for y in observed.values()):
            raise ValueError("Expected binary severity indicators")
        if rule.kind == "first":
            return list(batch[:count])
        if rule.kind in ("score", "reverse"):
            return sorted(batch, key=self.scores.__getitem__, reverse=rule.kind == "score")[:count]
        if rule.kind == "knn":
            priority = self._votes(batch, observed, rule.weighted)
        elif rule.kind == "centroid":
            priority = self._centroid_scores(batch, observed)
        elif rule.kind == "farthest":
            priority = dict.fromkeys(batch, 0)
        else:
            raise ValueError(f"Unknown priority rule {rule.kind}")
        if not rule.diverse and rule.kind != "farthest":
            return sorted(batch, key=lambda i: (priority[i], self.scores[i]), reverse=True)[:count]

        # A diversity preference can break a tie but cannot overrule a higher vote.
        gap = {i: min((self.dist[i][j] for j in tested), default=math.inf) for i in batch}
        picks = []
        for _ in range(count):
            best = max(gap, key=lambda i: (priority[i], gap[i], self.scores[i]))
            picks.append(best)
            del gap[best]
            for i in gap:
                gap[i] = min(gap[i], self.dist[i][best])
        return picks
