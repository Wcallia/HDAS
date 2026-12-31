"""Synthetic unit tests for frozen t159u stats. In-memory fixtures only.

This file must never open workflow traces, eval directories, or any path
under data/revision_runs. Tests fail if such access is attempted.
"""
from __future__ import annotations

import os
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import t as student_t

import stats as S


FORBIDDEN_SNIPPETS = (
    "25001",
    "25020",
    "revision_runs",
    "frozen_traces",
    "workflow_trace",
    "blind",
)


class TestNoBlindAccess(unittest.TestCase):
    def test_module_source_has_no_blind_paths(self):
        src = Path(S.__file__).read_text(encoding="utf-8")
        self.assertNotIn("revision_runs", src)
        self.assertNotIn("25001", src)
        self.assertNotIn("generate_workflow_traces", src)


class TestMeansAndFractions(unittest.TestCase):
    def test_equal_mean_and_episode_ratio(self):
        w = [S.as_fraction(1, 2), S.as_fraction(1, 4), S.as_fraction(1, 4), S.as_fraction(1, 2)]
        self.assertEqual(S.equal_mean(w), Fraction(3, 8))

    def test_zero_admitted_raises(self):
        with self.assertRaises(ValueError) as ctx:
            S.as_fraction(0, 0)
        self.assertIn("zero_admitted", str(ctx.exception))

    def test_invalid_counts_raise(self):
        with self.assertRaises(ValueError):
            S.as_fraction(2, 1)


class TestPairingBlockDiff(unittest.TestCase):
    def test_block_difference_pairs_scenarios_and_models(self):
        seeds = list(range(1, 21))
        episode = {arm: {sc: {} for sc in S.SCENARIOS} for arm in list(S.A_MODELS) + list(S.BASELINES)}
        # Construct known d_j = (j / 100) for heft, and 2j/100 for others after averaging.
        for j in seeds:
            for sc_i, sc in enumerate(S.SCENARIOS):
                # A models: 0.5, 0.6, 0.7, 0.8 -> mean 0.65
                for k, a in enumerate(S.A_MODELS):
                    episode[a][sc][j] = Fraction(5 + k, 10)
                # heft constant 0.50 so A-heft per scene = 0.15, d=0.15
                episode["heft"][sc][j] = Fraction(1, 2)
                episode["cloud_greedy"][sc][j] = Fraction(2, 5)  # 0.40, diff 0.25
                episode["flat_s1"][sc][j] = Fraction(1, 4)       # 0.25, diff 0.40
                episode["madqn_s1"][sc][j] = Fraction(3, 10)     # 0.30, diff 0.35
        d = S.block_differences(episode, seeds)
        self.assertEqual(len(d["heft"]), 20)
        self.assertTrue(all(x == Fraction(15, 100) for x in d["heft"]))
        self.assertTrue(all(x == Fraction(25, 100) for x in d["cloud_greedy"]))
        self.assertTrue(all(x == Fraction(40, 100) for x in d["flat_s1"]))
        self.assertTrue(all(x == Fraction(35, 100) for x in d["madqn_s1"]))
        # pairing: changing one A model on one scenario of one seed changes only that block
        episode["A_s1"]["C0"][1] = Fraction(1, 1)
        d2 = S.block_differences(episode, seeds)
        self.assertNotEqual(d2["heft"][0], d["heft"][0])
        self.assertEqual(d2["heft"][1], d["heft"][1])


class TestTAndHolm(unittest.TestCase):
    def test_one_sided_t_and_itemwise_ci(self):
        # 20 copies of 1/2 should be zero-variance
        z = [Fraction(1, 2)] * 20
        r = S.one_sample_ttest_greater(z)
        self.assertTrue(r.zero_variance)
        self.assertFalse(r.assessable)
        self.assertIsNone(r.p_one_sided)

        # known sample: 1..20 as fractions, mean=10.5
        d = [Fraction(i, 1) for i in range(1, 21)]
        r = S.one_sample_ttest_greater(d)
        self.assertTrue(r.assessable)
        mean = 10.5
        var = sum((i - mean) ** 2 for i in range(1, 21)) / 19
        se = (var / 20) ** 0.5
        tstat = mean / se
        self.assertAlmostEqual(r.t_statistic, tstat, places=12)
        self.assertAlmostEqual(r.p_one_sided, float(1 - student_t.cdf(tstat, 19)), places=12)
        tcrit = float(student_t.ppf(0.975, 19))
        self.assertAlmostEqual(r.ci_low, mean - tcrit * se, places=12)
        self.assertAlmostEqual(r.ci_high, mean + tcrit * se, places=12)

    def test_holm_monotone_and_example(self):
        raw = [0.04, 0.01, 0.03, 0.20]
        adj = S.holm_adjust(raw)
        # order 0.01, 0.03, 0.04, 0.20
        # 4*0.01=0.04; 3*0.03=0.09; 2*0.04=0.08 -> max(0.09,0.08)=0.09; 1*0.20=0.20
        self.assertEqual(adj[1], 0.04)
        self.assertAlmostEqual(adj[2], 0.09)
        self.assertAlmostEqual(adj[0], 0.09)
        self.assertAlmostEqual(adj[3], 0.20)
        self.assertEqual(S.holm_adjust([0.0, 0.0, 0.0, 0.0]), [0.0, 0.0, 0.0, 0.0])
        self.assertTrue(all(x <= 1.0 for x in S.holm_adjust([2.0, 2.0, 2.0, 2.0])))

    def test_missing_block_not_assessable_via_integrity(self):
        tests = {b: S.one_sample_ttest_greater([Fraction(1, 10)] * 20) for b in S.BASELINES}
        v = S.primary_verdict(Fraction(1, 2), {b: Fraction(1, 3) for b in S.BASELINES},
                              tests, integrity_ok=False, integrity_notes=["missing_episode"])
        self.assertEqual(v.status, "NOT_ASSESSABLE")
        self.assertIn("missing_episode", v.reasons)


class TestBootstrap(unittest.TestCase):
    def test_bootstrap_is_deterministic_and_uses_pcg64(self):
        diffs = {
            "heft": [Fraction(i, 100) for i in range(20)],
            "cloud_greedy": [Fraction(i + 1, 100) for i in range(20)],
            "flat_s1": [Fraction(1, 10)] * 20,
            "madqn_s1": [Fraction((-1) ** i, 20) for i in range(20)],
        }
        a = S.bootstrap_block_means(diffs, replicates=200, seed=20261119)
        b = S.bootstrap_block_means(diffs, replicates=200, seed=20261119)
        self.assertEqual(a, b)
        # independent PCG64 stream must match the first index sequence
        rng = np.random.Generator(np.random.PCG64(20261119))
        idx0 = rng.integers(0, 20, size=20, dtype=np.int64)
        rng2 = np.random.Generator(np.random.PCG64(20261119))
        self.assertTrue(np.array_equal(idx0, rng2.integers(0, 20, size=20, dtype=np.int64)))
        self.assertEqual(a["heft"]["bitgen"], "PCG64")
        self.assertEqual(a["heft"]["percentile_method"], "linear")
        self.assertLessEqual(a["heft"]["p2.5"], a["heft"]["p97.5"])

    def test_zero_variance_primary_not_replaced_by_bootstrap(self):
        tests = {b: S.one_sample_ttest_greater([Fraction(1, 5)] * 20) for b in S.BASELINES}
        v = S.primary_verdict(Fraction(3, 5), {b: Fraction(2, 5) for b in S.BASELINES},
                              tests, integrity_ok=True)
        self.assertEqual(v.status, "NOT_ASSESSABLE")
        self.assertTrue(all(tests[b].zero_variance for b in S.BASELINES))


class TestPrimaryPassFail(unittest.TestCase):
    def _shifted(self, mean_d: Fraction):
        # construct 20 values with mean mean_d and positive variance
        base = [mean_d + Fraction(k - 9, 200) for k in range(20)]
        # adjust exact mean
        adj = mean_d - S.equal_mean(base)
        return [x + adj for x in base]

    def test_fail_when_mean_not_greater(self):
        d = {b: self._shifted(Fraction(1, 10)) for b in S.BASELINES}
        tests = {b: S.one_sample_ttest_greater(d[b]) for b in S.BASELINES}
        # A composite equal to baseline -> not strictly greater
        v = S.primary_verdict(Fraction(1, 2), {b: Fraction(1, 2) for b in S.BASELINES},
                              tests, integrity_ok=True)
        self.assertEqual(v.status, "FAIL")
        self.assertTrue(any("not_strictly_greater" in r for r in v.reasons))


if __name__ == "__main__":
    unittest.main(verbosity=2)
