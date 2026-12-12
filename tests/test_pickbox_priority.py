"""Run directly with Python. No simulator or external packages required."""

import csv
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_pickbox_priority import (
    DATA,
    RULES,
    PickBoxPool,
    load,
    random_expectation,
    regions,
    replay,
)

from indago_lite.pickbox_priority import features, relevance, squared_deltas


def point(x, angle=0):
    return (x, 0, angle, 0, 0, 0)


class TestSelection(unittest.TestCase):
    def test_periodic_and_normalized(self):
        x = squared_deltas(point(-0.04, -math.pi + 0.02), point(0.14, math.pi - 0.02))
        self.assertAlmostEqual(x[0], 1)
        self.assertAlmostEqual(x[2], (0.04 / math.pi) ** 2)

    def test_constant_and_correlated(self):
        vectors = list(map(features, [point(0), point(0), point(.1), point(.1)]))
        self.assertEqual(relevance(vectors, {0: 1, 1: 1}), (1,) * 6)
        self.assertEqual(relevance(vectors, {0: 0, 1: 1}), (1,) * 6)
        self.assertAlmostEqual(relevance(vectors, {0: 0, 1: 0, 2: 1, 3: 1})[0], 5)

    def test_diversity_can_only_break_ties(self):
        configs = [point(x) for x in (0, 0, 0, 0, 0, .08, .01, .14, .02)]
        p = PickBoxPool(configs, [0] * 6 + [.1, .9, .3])
        labels = {i: int(i < 5) for i in range(6)}
        rule = RULES["diverse_feedback"]
        self.assertEqual(p.select([6, 7, 8], 2, labels, range(6), rule), [8, 6])
        self.assertEqual(p.select([6, 7, 8], 2, {}, [0], rule), [7, 8])

    def test_invalid_inputs(self):
        p = PickBoxPool([point(0), point(.1)], [0, 1])
        for batch, n, labels in [([1, 1], 1, {}), ([1], 2, {}), ([0], 1, {}),
                                 ([1], 1, {1: 1}), ([1], 1, {0: 2})]:
            with self.assertRaises(ValueError):
                p.select(batch, n, labels, [0], RULES["feedback"])

    def test_random_without_replacement(self):
        labels = [0] * 20 + [1, 1] + [0] * 78
        result = random_expectation(labels, {1: [0] * 100}, 5)
        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["regions_1"], round(1 - math.comb(8, 5) / math.comb(10, 5), 6))

    def test_no_unpaid_or_future_labels(self):
        p = PickBoxPool([point(i / 1000) for i in range(100)], list(range(100)))
        labels = [i % 3 == 0 for i in range(100)]
        for name, rule in RULES.items():
            with self.subTest(name=name):
                baseline = list(replay(p, labels, rule))
                used = {i for _, batch, _ in baseline for i in batch}
                flip = [y if i in used else not y for i, y in enumerate(labels)]
                self.assertEqual(baseline, list(replay(p, flip, rule)))
                flip = labels[:50] + [not y for y in labels[50:]]
                self.assertEqual(baseline[5][1], list(replay(p, flip, rule))[5][1])
                if not rule.feedback:
                    flip = labels[:20] + [not y for y in labels[20:]]
                    self.assertEqual([x[1] for x in baseline], [x[1] for x in replay(p, flip, rule)])

    def test_reveal_order(self):
        p = PickBoxPool([point(i / 1000) for i in range(100)], list(range(100)))

        class Oracle:
            def __init__(self):
                self.reads = []

            def __getitem__(self, index):
                self.reads.append(index)
                return index % 2

        for rule in RULES.values():
            oracle = Oracle()
            for _, chosen, _ in replay(p, oracle, rule, order=reversed(range(10))):
                self.assertEqual(oracle.reads, chosen)
                oracle.reads.clear()

    def test_archived_budgets_selection_and_labels(self):
        folder = DATA / "priority"
        with (folder / "trials.csv").open(encoding="utf-8") as stream:
            entries = list(csv.DictReader(stream))
        with (folder / "summary.csv").open(encoding="utf-8") as stream:
            summaries = list(csv.DictReader(stream))
        self.assertEqual(len(entries), 11 * 3 * 13 * 10)
        self.assertEqual(len(summaries), 11 * 3 * 14)
        summary = {(r["policy"], r["method"], r["rule"], int(r["budget"])): r for r in summaries}
        logs = {}
        for row in entries:
            key = row["policy"], row["method"], row["rule"], int(row["budget"])
            logs.setdefault(key, []).append(row)
        for policy in ("astra", "opus"):
            raw = json.loads((DATA / f"pick_box_{policy}_s2_raw_trials.json").read_bytes())
            for method, trials in raw.items():
                pool, labels = load(trials, method != "random")
                partition = {k: regions(pool.dist, k) for k in (5, 10, 20)}
                for name, rule in RULES.items():
                    for count in (3, 5, 7):
                        budget = 20 + 8 * count
                        key = policy, method, name, budget
                        paid = set()
                        hits = set()
                        for log, (trial, ids, n) in zip(
                            logs[key], replay(pool, labels, rule, count), strict=True
                        ):
                            self.assertEqual(int(log["trial"]), trial)
                            slots = [int(i) for i in log["slots"].split()]
                            self.assertEqual([trial * 10 + j for j in slots], ids)
                            self.assertEqual(len(ids), 10 if trial < 2 else count)
                            before = len(hits)
                            for slot in slots:
                                idx = trial * 10 + slot
                                self.assertNotIn(idx, paid)
                                paid.add(idx)
                                mode = trials[trial]["records"][slot]["failure_mode"]
                                if mode in ("drop_or_edge_collision", "fall", "spawn_or_physics"):
                                    hits.add(idx)
                            self.assertEqual(n, len(hits) - before)
                            self.assertEqual(n, int(log["hits"]))
                            self.assertEqual(len(paid), int(log["paid"]))
                            self.assertEqual(len(hits), int(log["cumulative_hits"]))
                        self.assertEqual(len(paid), budget)
                        self.assertEqual(len(hits), int(summary[key]["hits"]))
                        for k, ids in partition.items():
                            self.assertEqual(len({ids[i] for i in hits}),
                                             int(summary[key][f"regions_{k}"]))


if __name__ == "__main__":
    unittest.main()
