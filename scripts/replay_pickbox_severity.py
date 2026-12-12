"""Offline priority replay on archived BiGym PickBox candidates. Standard library only."""

import csv
import json
import math
import random
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "bigym2" / "pick_box"
OUT = DATA / "severity_replay"


def distance(x, y):
    """Squared distance scaled by the PickBox envelope and shortest box rotation."""
    delta = [abs(a - b) for a, b in zip(x, y, strict=True)]
    delta[2] = min(delta[2], math.tau - delta[2])
    widths = (0.18, 0.28, math.pi, 0.12, 0.16, 0.40)
    return sum((d / w) ** 2 for d, w in zip(delta, widths, strict=True))


def choose(pool, scores, neighbors, observed, k=5):
    """Only previously paid labels are accessible. Original scores break vote ties."""
    def priority(i):
        votes = 0
        count = 0
        for j in neighbors[i]:
            if j in observed:
                votes += observed[j]
                count += 1
                if count == k:
                    break
        return votes, scores[i]

    return sorted(pool, key=priority, reverse=True)[:5]


def prepare(trials):
    trials = sorted(trials, key=lambda t: t["trial"])
    assert [t["trial"] for t in trials] == list(range(10))
    assert all(len(t["records"]) == 10 for t in trials)
    rows = [r for t in trials for r in t["records"]]
    configs = [tuple(r["config"]) for r in rows]
    assert len(set(configs)) == 100
    assert all(r["failure"] and r["severity"] in (1, 2) for r in rows)
    assert all((r["severity"] == 2) == (r["failure_mode"] == "drop_or_edge_collision")
               for r in rows)
    scores = [r["predicted_failure"] for r in rows]
    labels = [int(r["severity"] >= 2) for r in rows]
    # Precompute distances without any labels. Unobserved points never vote.
    neighbors = [sorted(range(100), key=lambda j: distance(x, configs[j])) for x in configs]
    return scores, neighbors, labels


def replay(data, order):
    scores, neighbors, labels = data
    observed = {}
    frozen = {}
    for step, trial in enumerate(order):
        pool = list(range(10 * trial, 10 * trial + 10))
        warm = step < 2
        original = sorted(pool, key=scores.__getitem__, reverse=True)
        picks = {
            "score": pool if warm else original[:5],
            "reverse": pool if warm else original[-5:],
            "first": pool if warm else pool[:5],
            "static": pool if warm else choose(pool, scores, neighbors, frozen),
            "feedback": pool if warm else choose(pool, scores, neighbors, observed),
        }
        selected = picks["feedback"]
        assert not observed.keys() & set(pool)
        observed.update({i: labels[i] for i in selected})
        if warm:
            frozen.update(observed)
        yield {
            "trial": trial,
            "budget": len(selected),
            "random_expected": sum(labels[i] for i in pool) * len(selected) / len(pool),
            **{key: sum(labels[i] for i in ids) for key, ids in picks.items()},
            "score_slots": " ".join(str(i % 10) for i in picks["score"]),
            "feedback_slots": " ".join(str(i % 10) for i in selected),
        }


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    rng = random.Random(2411)
    orders = [rng.sample(range(10), 10) for _ in range(200)]
    details, summary = [], []
    for policy in ("astra", "opus"):
        path = DATA / f"pick_box_{policy}_s2_raw_trials.json"
        for method, trials in json.loads(path.read_text(encoding="utf-8")).items():
            if method == "random":  # no surrogate score
                continue
            group = {"policy": policy, "method": method}
            data = prepare(trials)
            rows = list(replay(data, range(10)))
            details.extend({**group, **row} for row in rows)
            metrics = ("budget", "random_expected", "first", "score", "reverse", "static", "feedback")
            totals = {key: sum(r[key] for r in rows) for key in metrics}
            assert totals["budget"] == 60
            # Order sensitivity reuses cases and does not provide independent replications.
            diffs = [sum(r["feedback"] - r["score"] for r in replay(data, order))
                     for order in orders]
            summary.append({
                **group, **totals, "warm_hits": sum(r["score"] for r in rows[:2]),
                "shuffle_mean_delta": round(mean(diffs), 3),
                "shuffle_wins_of_200": sum(d > 0 for d in diffs),
                "shuffle_losses_of_200": sum(d < 0 for d in diffs),
            })
    write("trials.csv", details)
    write("summary.csv", summary)


if __name__ == "__main__":
    main()
