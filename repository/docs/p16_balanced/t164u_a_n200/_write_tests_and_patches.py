# -*- coding: utf-8 -*-
from pathlib import Path
DOC = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103\docs\p16_balanced\t164u_a_n200")

tests = r'''"""Synthetic unit tests for t164u stats. In-memory fixtures only.

This file must never open workflow traces, eval directories, or any path
under data/revision_runs. Tests fail if such access is attempted.
"""
from __future__ import annotations

import math
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

import stats as S


class TestNoEvalAccess(unittest.TestCase):
    def test_module_source_has_no_eval_paths(self):
        src = Path(S.__file__).read_text(encoding="utf-8")
        self.assertNotIn("revision_runs", src)
        self.assertNotIn("generate_workflow_traces", src)
        self.assertNotIn("26001", src)
        self.assertNotIn("25001", src)
        self.assertNotIn("bootstrap", src.lower())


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
    def test_block_difference_pairs_scenarios_and_models_n200(self):
        seeds = list(range(1, 201))
        episode = {arm: {sc: {} for sc in S.SCENARIOS} for arm in list(S.A_MODELS) + list(S.BASELINES)}
        for j in seeds:
            for sc in S.SCENARIOS:
                for k, a in enumerate(S.A_MODELS):
                    episode[a][sc][j] = Fraction(5 + k, 10)  # mean 0.65
                episode["heft"][sc][j] = Fraction(1, 2)
                episode["cloud_greedy"][sc][j] = Fraction(2, 5)
                episode["flat_s1"][sc][j] = Fraction(1, 4)
                episode["madqn_s1"][sc][j] = Fraction(3, 10)
        d = S.block_differences(episode, seeds)
        self.assertEqual(len(d["heft"]), 200)
        self.assertEqual(S.N_BLOCKS, 200)
        self.assertTrue(all(x == Fraction(15, 100) for x in d["heft"]))
        self.assertTrue(all(x == Fraction(25, 100) for x in d["cloud_greedy"]))
        self.assertTrue(all(x == Fraction(40, 100) for x in d["flat_s1"]))
        self.assertTrue(all(x == Fraction(35, 100) for x in d["madqn_s1"]))
        episode["A_s1"]["C0"][1] = Fraction(1, 1)
        d2 = S.block_differences(episode, seeds)
        self.assertNotEqual(d2["heft"][0], d["heft"][0])
        self.assertEqual(d2["heft"][1], d["heft"][1])
        # macro composite uses 200 equal episode weights then 4 scenes then 4 A seeds
        a_comp = S.a_arm_composite(episode, seeds)
        self.assertIsInstance(a_comp, Fraction)


class TestTSfLogsfAndHolm(unittest.TestCase):
    def test_zero_variance_not_assessable_n200(self):
        z = [Fraction(1, 2)] * 200
        r = S.one_sample_ttest_greater(z)
        self.assertTrue(r.zero_variance)
        self.assertFalse(r.assessable)
        self.assertIsNone(r.p_one_sided)
        self.assertEqual(r.df, 199)

    def test_one_sided_t_df199_matches_sf(self):
        d = [Fraction(i, 1) for i in range(1, 201)]
        r = S.one_sample_ttest_greater(d)
        self.assertTrue(r.assessable)
        self.assertEqual(r.n, 200)
        self.assertEqual(r.df, 199)
        mean = 100.5
        var = sum((i - mean) ** 2 for i in range(1, 201)) / 199
        se = (var / 200) ** 0.5
        tstat = mean / se
        self.assertAlmostEqual(r.t_statistic, tstat, places=12)
        expected_p = float(student_t.sf(tstat, 199))
        expected_logsf = float(student_t.logsf(tstat, 199))
        # moderate p should be stored as a float, not underflow
        self.assertFalse(r.p_underflow)
        self.assertIsNotNone(r.p_one_sided)
        self.assertAlmostEqual(r.p_one_sided, expected_p, places=12)
        self.assertAlmostEqual(r.p_logsf, expected_logsf, places=12)
        tcrit = float(student_t.ppf(0.975, 199))
        self.assertAlmostEqual(r.ci_low, mean - tcrit * se, places=12)
        self.assertAlmostEqual(r.ci_high, mean + tcrit * se, places=12)

    def test_extreme_t_sf_logsf_not_exact_zero(self):
        # Huge positive mean with tiny residual variance -> enormous t
        d = [Fraction(1000) + Fraction(k, 10**9) for k in range(200)]
        # center slightly so variance is not exact zero
        r = S.one_sample_ttest_greater(d)
        self.assertTrue(r.assessable)
        self.assertGreater(r.t_statistic, 1000)
        cdf_complement = float(1.0 - student_t.cdf(r.t_statistic, 199))
        sf = float(student_t.sf(r.t_statistic, 199))
        logsf = float(student_t.logsf(r.t_statistic, 199))
        # 1-cdf may underflow to exact 0; sf/logsf are the required path
        self.assertAlmostEqual(r.p_logsf, logsf, places=10)
        self.assertNotEqual(r.p_one_sided_sci, "0")
        self.assertNotEqual(r.p_one_sided_sci, "0.0")
        if cdf_complement == 0.0 or sf == 0.0:
            self.assertTrue(r.p_underflow)
            self.assertIsNone(r.p_one_sided)
            self.assertTrue(r.p_one_sided_sci.startswith("10^("))
            self.assertLess(r.p_log10, -300)
        else:
            # if the platform still represents p, it must match sf not a claimed exact 0
            self.assertEqual(r.p_one_sided, sf)
            self.assertNotEqual(r.p_one_sided, 0.0)
        # logsf must be finite and very negative
        self.assertTrue(math.isfinite(r.p_logsf))
        self.assertLess(r.p_logsf, -50)

    def test_holm_monotone_and_example(self):
        raw = [0.04, 0.01, 0.03, 0.20]
        adj = S.holm_adjust(raw)
        self.assertEqual(adj[1], 0.04)
        self.assertAlmostEqual(adj[2], 0.09)
        self.assertAlmostEqual(adj[0], 0.09)
        self.assertAlmostEqual(adj[3], 0.20)
        self.assertEqual(S.holm_adjust([0.0, 0.0, 0.0, 0.0]), [0.0, 0.0, 0.0, 0.0])
        self.assertTrue(all(x <= 1.0 for x in S.holm_adjust([2.0, 2.0, 2.0, 2.0])))
        # monotonicity in the ordered adjusted values
        ordered = [adj[i] for i in sorted(range(4), key=lambda i: raw[i])]
        self.assertEqual(ordered, sorted(ordered))

    def test_missing_block_not_assessable_via_integrity(self):
        tests = {b: S.one_sample_ttest_greater([Fraction(1, 10)] * 200) for b in S.BASELINES}
        v = S.primary_verdict(Fraction(1, 2), {b: Fraction(1, 3) for b in S.BASELINES},
                              tests, integrity_ok=False, integrity_notes=["missing_episode"])
        self.assertEqual(v.status, "NOT_ASSESSABLE")
        self.assertIn("missing_episode", v.reasons)


class TestPrimaryPassFail(unittest.TestCase):
    def _shifted(self, mean_d: Fraction):
        base = [mean_d + Fraction(k - 99, 2000) for k in range(200)]
        adj = mean_d - S.equal_mean(base)
        return [x + adj for x in base]

    def test_fail_when_mean_not_greater(self):
        d = {b: self._shifted(Fraction(1, 10)) for b in S.BASELINES}
        tests = {b: S.one_sample_ttest_greater(d[b]) for b in S.BASELINES}
        v = S.primary_verdict(Fraction(1, 2), {b: Fraction(1, 2) for b in S.BASELINES},
                              tests, integrity_ok=True)
        self.assertEqual(v.status, "FAIL")
        self.assertTrue(any("not_strictly_greater" in r for r in v.reasons))

    def test_zero_variance_primary_is_not_assessable(self):
        tests = {b: S.one_sample_ttest_greater([Fraction(1, 5)] * 200) for b in S.BASELINES}
        v = S.primary_verdict(Fraction(3, 5), {b: Fraction(2, 5) for b in S.BASELINES},
                              tests, integrity_ok=True)
        self.assertEqual(v.status, "NOT_ASSESSABLE")
        self.assertTrue(all(tests[b].zero_variance for b in S.BASELINES))


if __name__ == "__main__":
    unittest.main(verbosity=2)
'''
(DOC/"test_stats_synthetic.py").write_text(tests, encoding="utf-8")
print("wrote tests")

# Patch generate_traces.py
g = (DOC/"generate_traces.py").read_text(encoding="utf-8")
g = g.replace('"""Generate 25001-25020 traces for four scenarios. Run only after the freeze commit."""',
              '"""Generate 26001-26200 traces for four scenarios. Run only after the freeze commit."""')
g = g.replace("BLIND_END, BLIND_START, OUT, PYTHON, ROOT, SCENARIOS, SETTINGS, TRACE_CAP_S,",
              "BLIND_END, BLIND_START, N_EPISODES, OUT, PYTHON, ROOT, SCENARIOS, SETTINGS, TRACE_CAP_S,")
g = g.replace('require(len(files) == 20, "expected 20 traces in " + str(dest))',
              'require(len(files) == N_EPISODES, "expected %d traces in " % N_EPISODES + str(dest))')
(DOC/"generate_traces.py").write_text(g, encoding="utf-8")
print("patched generate_traces")

# Patch independent_recompute: drop bootstrap
ir = (DOC/"independent_recompute.py").read_text(encoding="utf-8")
ir = ir.replace("Independent recompute and t159u statistics", "Independent recompute and t164u statistics")
# remove boot lines if present
old_boot = """    boot = S.bootstrap_block_means(diffs)
"""
if old_boot in ir:
    ir = ir.replace(old_boot, "    # t164u: no bootstrap procedure (not a gate, not carried forward).\n")
ir = ir.replace('        "bootstrap_sensitivity": boot,\n', "")
(DOC/"independent_recompute.py").write_text(ir, encoding="utf-8")
print("patched independent_recompute, has_bootstrap", "bootstrap" in ir)

# Patch run_eval_32.py
r = (DOC/"run_eval_32.py").read_text(encoding="utf-8")
r = r.replace("HDAS_T159U_INPUT", "HDAS_T164U_INPUT")
r = r.replace("HDAS_T159U_OUTPUT", "HDAS_T164U_OUTPUT")
r = r.replace("N_JOBS, OUT, PROTO, PYTHON, ROOT, SETTINGS, TRAIN_INTEGRITY, a_checkpoint,",
              "N_EPISODES, N_JOBS, OUT, PROTO, PROTECTED_OUTPUTS, PYTHON, ROOT, SETTINGS, TRAIN_INTEGRITY, a_checkpoint,")
# remove old local PROTECTED_OUTPUTS tuple if present — keep import from common
# The copied file defines PROTECTED_OUTPUTS locally. Remove that assignment block and use common.
# We'll replace the local tuple by aliasing if needed.
# Hardcoded 20 episodes
r = r.replace('"--eval_episodes", "20"', '"--eval_episodes", str(N_EPISODES)')
r = r.replace('require(len(set(seeds)) == 20, "duplicate seeds " + name)',
              'require(len(set(seeds)) == N_EPISODES, "duplicate seeds " + name)')
(DOC/"run_eval_32.py").write_text(r, encoding="utf-8")
print("patched run_eval_32 prelim")
# show remaining 20 / 25001 / PROTECTED
text = (DOC/"run_eval_32.py").read_text(encoding="utf-8")
for i,line in enumerate(text.splitlines(),1):
    if any(s in line for s in (" == 20", "PROTECTED_OUTPUTS", "25001", "eval_episodes", "not dest.exists", "existing eval")):
        print(f"{i}: {line}")
