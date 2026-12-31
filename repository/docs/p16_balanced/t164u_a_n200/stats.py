"""t164u statistical procedures for the P16 A-arm n=200 independent validation.

Self-contained. Must not import evaluation drivers or open workflow-trace /
eval-output paths. Synthetic unit tests use in-memory fixtures only.

Definitions (frozen before generation of the registered input range (see the freeze protocol)):

* Episode WSR = success_workflows / admitted_workflows (ratio, not percent).
* Scenario WSR = equal mean of 200 episode WSRs.
* Model composite WSR = equal mean of four scenario WSRs.
* A-arm composite WSR = equal mean of A1..A4 composite WSRs.
* For each baseline and each evaluation seed j in the 200-block series:
    d_j = mean_over_4_scenarios(
        mean_over_A1..A4(episode_WSR_{j,scenario,A})
        - baseline_episode_WSR_{j,scenario}
    )
  Four models or four scenarios are never treated as extra independent samples.

Primary tests: one-sample t-test of H1: mean(d) > 0 on the 200 d_j
(df = 199), four baselines, Holm-adjusted p-values. The upper tail uses
scipy.stats.t.sf (and t.logsf). Extremely small p-values are recorded with
log p / scientific notation and are never displayed as the exact number 0.
Itemwise two-sided 95% Student-t confidence intervals are reported and are
not simultaneous intervals.

If sample variance of d is zero, the t-test is not available and the
statistical condition is NOT_ASSESSABLE. The primary test is not replaced.

No supplementary resampling procedure is part of this experiment. The prior 20-block sensitivity analysis is not carried forward as a required or optional gate.

Statistical conclusions are limited to the four fixed A 8k checkpoints and
the four fixed baselines on the agreed input-generation distribution.
They do not claim significance for a super-population of training seeds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from math import sqrt
from typing import Mapping, Sequence

from scipy.stats import t as student_t

T_CI_LEVEL = 0.95
HOLM_ALPHA = 0.05
N_BLOCKS = 200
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


def format_p(p: float | None, logsf_val: float | None) -> dict:
    """Record a one-sided p-value without presenting underflow as exact 0."""
    if p is None or logsf_val is None:
        return {
            "p_one_sided": None,
            "p_underflow": False,
            "p_one_sided_sci": None,
            "p_logsf": None,
            "p_log10": None,
        }
    if logsf_val is None or not math.isfinite(logsf_val):
        return {
            "p_one_sided": None,
            "p_underflow": True,
            "p_one_sided_sci": "<10^(-inf)",
            "p_logsf": float("-inf") if (logsf_val is not None and logsf_val < 0) else None,
            "p_log10": float("-inf") if (logsf_val is not None and logsf_val < 0) else None,
        }
    log10 = logsf_val / math.log(10.0)
    underflow = (p == 0.0) or (p < 1e-300)
    if underflow:
        sci = f"10^({log10:.12f})"
        p_out = None
    else:
        sci = format(p, ".16g")
        p_out = float(p)
    return {
        "p_one_sided": p_out,
        "p_underflow": underflow,
        "p_one_sided_sci": sci,
        "p_logsf": float(logsf_val),
        "p_log10": float(log10),
    }


@dataclass
class TTestResult:
    n: int
    mean: Fraction
    variance: Fraction
    t_statistic: float | None
    df: int
    p_one_sided: float | None
    p_logsf: float | None
    p_log10: float | None
    p_underflow: bool
    p_one_sided_sci: str | None
    ci_low: float | None
    ci_high: float | None
    zero_variance: bool
    assessable: bool
    note: str = ""


def one_sample_ttest_greater(d: Sequence[Fraction]) -> TTestResult:
    n = len(d)
    if n < 2:
        return TTestResult(n, equal_mean(d) if d else Fraction(0), Fraction(0),
                           None, max(n - 1, 0), None, None, None, False, None,
                           None, None, False, False, "need_at_least_two_blocks")
    mean = equal_mean(d)
    var = sum((x - mean) ** 2 for x in d) / (n - 1)
    if var == 0:
        return TTestResult(n, mean, var, None, n - 1, None, None, None, False, None,
                           None, None, True, False, "zero_variance_t_test_unavailable")
    se = sqrt(float(var) / n)
    tstat = float(mean) / se
    df = n - 1
    # Upper tail: sf = 1-cdf, but sf/logsf avoid cancellation and exact-zero display.
    p = float(student_t.sf(tstat, df))
    logsf_val = float(student_t.logsf(tstat, df))
    prec = format_p(p, logsf_val)
    tcrit = float(student_t.ppf(0.5 + T_CI_LEVEL / 2.0, df))
    return TTestResult(
        n=n, mean=mean, variance=var, t_statistic=tstat, df=df,
        p_one_sided=prec["p_one_sided"], p_logsf=prec["p_logsf"],
        p_log10=prec["p_log10"], p_underflow=prec["p_underflow"],
        p_one_sided_sci=prec["p_one_sided_sci"],
        ci_low=float(mean) - tcrit * se, ci_high=float(mean) + tcrit * se,
        zero_variance=False, assessable=True,
        note="two_sided_95pct_t_interval_is_itemwise_not_simultaneous; upper_tail=scipy.stats.t.sf",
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


@dataclass
class PrimaryVerdict:
    status: str  # PASS / FAIL / NOT_ASSESSABLE
    reasons: list[str] = field(default_factory=list)
    comparisons: dict = field(default_factory=dict)
    tests: dict = field(default_factory=dict)


def _holm_numeric(t: TTestResult) -> float:
    """Numeric p used in Holm; underflow is treated as 0 for the product, with log recorded separately."""
    if t.p_one_sided is not None:
        return float(t.p_one_sided)
    if t.p_underflow:
        return 0.0
    raise ValueError("missing_p_for_holm")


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
    pvals = [_holm_numeric(tests[b]) for b in BASELINES]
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
        raw_rec = format_p(pvals[i] if pvals[i] > 0 else (0.0 if tests[b].p_underflow else pvals[i]), tests[b].p_logsf)
        # raw p already on the test object; Holm may still underflow
        if adj[i] == 0.0 and (tests[b].p_underflow or pvals[i] == 0.0):
            # Holm of an underflowing raw p is also underflowing; do not display as exact 0
            test_out[b]["p_raw"] = tests[b].p_one_sided
            test_out[b]["p_raw_sci"] = tests[b].p_one_sided_sci
            test_out[b]["p_holm"] = None
            test_out[b]["p_holm_underflow"] = True
            test_out[b]["p_holm_sci"] = tests[b].p_one_sided_sci
        else:
            test_out[b]["p_raw"] = tests[b].p_one_sided
            test_out[b]["p_raw_sci"] = tests[b].p_one_sided_sci
            test_out[b]["p_holm"] = adj[i]
            test_out[b]["p_holm_underflow"] = False
            test_out[b]["p_holm_sci"] = format(adj[i], ".16g")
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
        "p_one_sided_sci": t.p_one_sided_sci,
        "p_logsf": t.p_logsf,
        "p_log10": t.p_log10,
        "p_underflow": t.p_underflow,
        "ci95_low": t.ci_low,
        "ci95_high": t.ci_high,
        "zero_variance": t.zero_variance,
        "assessable": t.assessable,
        "note": t.note,
    }
