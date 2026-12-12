"""Checks for issue #29 against the archive and the repository's scalar search."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import diagnose_reach_hc as diag

from indago_lite.search import HillClimbingGenerator


class TestReachDiagnosis(unittest.TestCase):
    def test_archive(self):
        raw = json.loads((diag.DATA / "raw_envelope_trials.json").read_text())
        audit = json.loads((diag.DATA / "surrogate_drift_audit.json").read_text())
        starts, details = diag.reconstruct(raw, audit)
        self.assertEqual(len(np.unique(starts[diag.HC], axis=0)), 190)
        stats, _, _, regions = diag.archive(raw, details)
        for name, one in [(diag.HC, 185), (diag.RND, 184)]:
            self.assertEqual(stats[name]["changed_counts"]["1"], one)
            self.assertEqual(sum(r["n"] for r in regions if r["method"] == name), 200)
        self.assertEqual(stats["overlap"][diag.HC], [7, 7])
        self.assertEqual(stats["overlap"][diag.SAMP], [165, 173])
        gaps = stats["sampling_minus_hc"]
        self.assertAlmostEqual(gaps["predicted"]["mean"] + gaps["residual"]["mean"], 0.52)

    def test_slice(self):
        surface = diag.Slice()
        pts = np.indices((41, 41)).reshape(2, -1).T / 40
        np.testing.assert_allclose(surface(pts), surface.grid.ravel(), atol=1e-12)
        q = np.array([[0.136, 0.462], [0.559, 0.103]])
        for j, offset in enumerate(np.eye(2) * 1e-6):
            diff = (surface(q + offset) - surface(q - offset)) / 2e-6
            np.testing.assert_allclose(surface(q, True)[:, j], diff, atol=1e-8)
        checks = diag.audit_slice(surface)
        self.assertEqual(sum(r["top_blocked"] for r in checks), 20)
        self.assertEqual(sum(r["top_blocked"] and r["alternate_gain"] > 0 for r in checks), 18)

    def test_vectorized_matches_repository(self):
        surface = diag.Slice()
        space = diag.ConfigSpace(np.zeros(2), np.ones(2))
        start = np.random.default_rng(25).random((4, 2))
        # Feed the original generator exactly the step draws of the batched code.
        draws = np.random.default_rng(292901).random((20, 2, len(start), 50))[:, 1]

        class Adapter:
            def predict_proba(self, x):
                return surface((x + 1) / 2)

            def saliency(self, x):
                return surface((x[None] + 1) / 2, True)[0] / 2

        class Draws:
            def __init__(self, i):
                self.steps = iter(draws[:, i].ravel())

            def uniform(self, low, high):
                return low + (high - low) * next(self.steps)

        scores, points, _ = diag.search(surface, start, "top")
        for i, point in enumerate(start):
            gen = HillClimbingGenerator(
                space, Adapter(), mutation="saliency", max_evals=1000, rng=Draws(i)
            )
            gen._seed = point.copy
            result = gen.generate(1)[0]
            self.assertEqual(result.evaluations, 1001)
            np.testing.assert_allclose(result.config, points[i], atol=1e-10)
            self.assertAlmostEqual(result.predicted_failure, scores[i])

    def test_fallback(self):
        def linear(x, grad=False):
            if grad:
                return np.broadcast_to([2.0, 1.0], x.shape)
            return 2 * x[:, 0] + x[:, 1]

        start = np.array([[1.0, 0.0]])
        original, _, _ = diag.search(linear, start, "top")
        fixed, _, _ = diag.search(linear, start, "fallback")
        self.assertEqual(original[0], 2.0)
        self.assertGreater(fixed[0], 2.99)


if __name__ == "__main__":
    unittest.main()
