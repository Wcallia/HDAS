"""Frozen t159u statistical procedures for the P16 A-arm independent validation.

This module is self-contained. It must not import evaluation drivers or open
any workflow-trace / eval-output paths. Synthetic unit tests use in-memory
fixtures only.

Definitions (t159u, frozen before generation of the registered input range):

* Episode WSR = success_workflows / admitted_workflows (ratio, not percent).
* Scenario WSR = equal mean of 20 episode WSRs.
* Model composite WSR = equal mean of four scenario WSRs.
* A-arm composite WSR = equal mean of A1..A4 composite WSRs.
* For each baseline and each evaluation seed j in the 20-block series:
    d_j = mean_over_4_scenarios(
        mean_over_A1..A4(episode_WSR_{j,scenario,A})
        - baseline_episode_WSR_{j,scenario}
    )
  Four models or four scenarios are never treated as extra independent samples.

Primary tests: one-sample t-test of H1: mean(d) > 0 on the 20 d_j, four
baselines, Holm-adjusted p-values. Itemwise two-sided 95% Student-t
confidence intervals are reported and are not simultaneous intervals.

If sample variance of d is zero, the t-test is not available and the
statistical condition is NOT_ASSESSABLE. The primary test is not replaced.

Supplementary bootstrap: 20,000 with-replacement draws of the 20 complete
blocks, NumPy Generator(PCG64(20261119)), preserving within-block pairing.
Percentiles use numpy.percentile(..., method="linear") at 2.5 and 97.5.
Bootstrap does not replace the primary pass/fail rule.

Quantile convention (frozen): NumPy 1.26 `percentile` default `method="linear"`
(hyndman-fan type 7).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from math import sqrt
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import t as student_t

BOOTSTRAP_SEED = 20261119
BOOTSTRAP_REPLICATES = 20000
BOOTSTRAP_BITGEN = "PCG64"
PERCENTILE_METHOD = "linear"
PERCENTILE_LO = 2.5
PERCENTILE_HI = 97.5
T_CI_LEVEL = 0.95
HOLM_ALPHA = 0.05
N_BLOCKS = 20
SCENARIOS = ("C0", "slack3", "ratio20", "stress")
A_MODELS = ("A_s1", "A_s2", "A_s3", "A_s4")
BASELINES = ("heft", "cloud_greedy", "flat_s1", "madqn_s1")


def as_fraction(success: int, admitted: int) -> Fraction:
    if admitted == 0:
        raise ValueError("zero_admitted")
    if success < 0 or admitted < 0 or success > admitted:
        raise ValueError("invalid_success_admitted")
    return Fraction(success, admitted)


def equal_mean(values: Sequence[Fraction]) -> Fraction:
    if not values:
        raise ValueError("empty_mean")
    return sum(values, Fraction(0)) / len(values)


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, monotone, capped at 1."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: (pvalues[i], i))
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        raw = (m - rank) * float(pvalues[i])
        running = max(running, min(1.0, raw))
        adjusted[i] = running
    return adjusted


@dataclass
class TTestResult:
    n: int
    mean: Fraction
    variance: Fraction
    t_statistic: float | None
    df: int
    p_one_sided: float | None
    ci_low: float | None
    ci_high: float | None
    zero_variance: bool
    assessable: bool
    note: str = ""


def one_sample_ttest_greater(d: Sequence[Fraction]) -> TTestResult:
    n = len(d)
    if n < 2:
        return TTestResult(n, equal_mean(d) if d else Fraction(0), Fraction(0),
                           None, max(n - 1, 0), None, None, None, False, False,
                           "need_at_least_two_blocks")
    mean = equal_mean(d)
    var = sum((x - mean) ** 2 for x in d) / (n - 1)
    if var == 0:
        return TTestResult(n, mean, var, None, n - 1, None, None, None, True, False,
                           "zero_variance_t_test_unavailable")
    se = sqrt(float(var) / n)
    tstat = float(mean) / se
    df = n - 1
    p = float(1.0 - student_t.cdf(tstat, df))
    tcrit = float(student_t.ppf(0.5 + T_CI_LEVEL / 2.0, df))
    return TTestResult(
        n=n, mean=mean, variance=var, t_statistic=tstat, df=df,
        p_one_sided=p, ci_low=float(mean) - tcrit * se, ci_high=float(mean) + tcrit * se,
        zero_variance=False, assessable=True,
        note="two_sided_95pct_t_interval_is_itemwise_not_simultaneous",
    )


def block_differences(
    episode_wsr: Mapping[str, Mapping[str, Mapping[int, Fraction]]],
    seeds: Sequence[int],
) -> dict[str, list[Fraction]]:
    """episode_wsr[arm][scenario][seed] -> Fraction WSR.

    d_j[baseline] = mean_sc( mean_A(WSR_A) - WSR_baseline ) for seed j.
    """
    out = {b: [] for b in BASELINES}
    for seed in seeds:
        for baseline in BASELINES:
            per_sc = []
            for sc in SCENARIOS:
                a_mean = equal_mean([episode_wsr[a][sc][seed] for a in A_MODELS])
                per_sc.append(a_mean - episode_wsr[baseline][sc][seed])
            out[baseline].append(equal_mean(per_sc))
    return out


def model_composite(episode_wsr_model: Mapping[str, Mapping[int, Fraction]], seeds: Sequence[int]) -> Fraction:
    sc_means = [equal_mean([episode_wsr_model[sc][s] for s in seeds]) for sc in SCENARIOS]
    return equal_mean(sc_means)


def a_arm_composite(episode_wsr: Mapping[str, Mapping[str, Mapping[int, Fraction]]], seeds: Sequence[int]) -> Fraction:
    return equal_mean([model_composite(episode_wsr[a], seeds) for a in A_MODELS])


def bootstrap_block_means(
    diffs: Mapping[str, Sequence[Fraction]],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, float]]:
    """Resample 20 complete blocks with replacement; keep pairing.

    For each replicate, the same block indices are used for every baseline.
    """
    baselines = list(diffs.keys())
    n = len(next(iter(diffs.values())))
    if any(len(diffs[b]) != n for b in baselines):
        raise ValueError("baseline_block_length_mismatch")
    rng = np.random.Generator(np.random.PCG64(seed))
    arrays = {b: np.array([float(x) for x in diffs[b]], dtype=np.float64) for b in baselines}
    store = {b: np.empty(replicates, dtype=np.float64) for b in baselines}
    for r in range(replicates):
        idx = rng.integers(0, n, size=n, dtype=np.int64)
        for b in baselines:
            store[b][r] = float(arrays[b][idx].mean())
    out = {}
    for b in baselines:
        lo, hi = np.percentile(store[b], [PERCENTILE_LO, PERCENTILE_HI], method=PERCENTILE_METHOD)
        out[b] = {
            "p2.5": float(lo),
            "p97.5": float(hi),
            "replicates": replicates,
            "seed": seed,
            "bitgen": BOOTSTRAP_BITGEN,
            "percentile_method": PERCENTILE_METHOD,
        }
    return out


@dataclass
class PrimaryVerdict:
    status: str  # PASS / FAIL / NOT_ASSESSABLE
    reasons: list[str] = field(default_factory=list)
    comparisons: dict = field(default_factory=dict)
    tests: dict = field(default_factory=dict)


def primary_verdict(
    a_mean: Fraction,
    baseline_means: Mapping[str, Fraction],
    tests: Mapping[str, TTestResult],
    integrity_ok: bool,
    integrity_notes: Sequence[str] = (),
) -> PrimaryVerdict:
    if not integrity_ok:
        return PrimaryVerdict("NOT_ASSESSABLE", list(integrity_notes) or ["integrity_failed"], {}, {})
    if any(not tests[b].assessable for b in BASELINES):
        notes = [f"{b}:{tests[b].note}" for b in BASELINES if not tests[b].assessable]
        return PrimaryVerdict("NOT_ASSESSABLE", notes, {}, {k: _test_dict(v) for k, v in tests.items()})
    pvals = [tests[b].p_one_sided for b in BASELINES]
    adj = holm_adjust(pvals)
    comps = {}
    beats = True
    for b in BASELINES:
        comps[b] = {
            "A_minus_baseline": str(a_mean - baseline_means[b]),
            "A_strictly_greater": a_mean > baseline_means[b],
            "A": str(a_mean),
            "baseline": str(baseline_means[b]),
        }
        if not (a_mean > baseline_means[b]):
            beats = False
    holm_ok = all(p <= HOLM_ALPHA for p in adj)
    test_out = {}
    for i, b in enumerate(BASELINES):
        test_out[b] = _test_dict(tests[b])
        test_out[b]["p_raw"] = pvals[i]
        test_out[b]["p_holm"] = adj[i]
    if beats and holm_ok and integrity_ok:
        return PrimaryVerdict("PASS", ["all_predeclared_conditions_met"], comps, test_out)
    reasons = []
    if not beats:
        reasons.append("A_composite_not_strictly_greater_than_every_baseline")
    if not holm_ok:
        reasons.append("holm_adjusted_p_not_all_le_0.05")
    return PrimaryVerdict("FAIL", reasons, comps, test_out)


def _test_dict(t: TTestResult) -> dict:
    return {
        "n": t.n,
        "mean": str(t.mean),
        "mean_float": float(t.mean),
        "variance": str(t.variance),
        "t_statistic": t.t_statistic,
        "df": t.df,
        "p_one_sided": t.p_one_sided,
        "ci95_low": t.ci_low,
        "ci95_high": t.ci_high,
        "zero_variance": t.zero_variance,
        "assessable": t.assessable,
        "note": t.note,
    }
