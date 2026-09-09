"""Phase 5 — bootstrap confidence intervals.

The trim sweep at N=25 produced an F1 that bounced 12 points between adjacent
ratios and a recommender that proudly reported a number that was pure sampling
noise. The fix is to never report a metric without its uncertainty.

bootstrap_mean_ci      : a +/- band on any averaged metric (e.g. F1).
bootstrap_paired_delta_ci : a band on the DIFFERENCE vs baseline, using paired
                            resampling (same requests resampled for both), so it
                            answers the only question that matters about a delta:
                            does its confidence interval exclude zero, or not?

If the interval includes 0, the "improvement" or "regression" is not
distinguishable from noise at this sample size. That single check would have
caught the 0.40 "miracle."
"""

import random
from typing import List, Tuple

from scipy.stats import norm


def bootstrap_mean_ci(values: List[float], B: int = 1000, alpha: float = 0.05,
                      seed: int = 0) -> Tuple[float, float, float]:
    """Return (point_estimate, ci_low, ci_high) for the mean of `values`."""
    if not values:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(B):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    point = sum(values) / n
    lo = means[int((alpha / 2) * B)]
    hi = means[int((1 - alpha / 2) * B)]
    return point, lo, hi


def bootstrap_paired_delta_ci(base_vals: List[float], cand_vals: List[float],
                              B: int = 1000, alpha: float = 0.05,
                              seed: int = 0) -> Tuple[float, float, float]:
    """Return (delta_point, delta_low, delta_high) for mean(cand) - mean(base).

    Paired: each bootstrap iteration resamples request indices once and applies
    them to BOTH arrays, so the per-request correlation is preserved and the
    band reflects the uncertainty of the difference, not of each side separately.
    """
    n = len(base_vals)
    if n == 0 or n != len(cand_vals):
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    deltas = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        b = sum(base_vals[i] for i in idx) / n
        c = sum(cand_vals[i] for i in idx) / n
        deltas.append(c - b)
    deltas.sort()
    point = (sum(cand_vals) / n) - (sum(base_vals) / n)
    lo = deltas[int((alpha / 2) * B)]
    hi = deltas[int((1 - alpha / 2) * B)]
    return point, lo, hi


def significance(delta_low: float, delta_high: float) -> str:
    """Classify a delta CI: real improvement, real regression, or noise."""
    if delta_low > 0:
        return "+ real"
    if delta_high < 0:
        return "- real"
    return "ns"  # not significant — interval spans 0
def minimum_detectable_effect(
    paired_differences: List[float],
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Estimate the minimum detectable absolute effect.

    The input contains per-request paired differences:
        candidate_metric - baseline_metric

    Returns the approximate minimum effect size detectable with the
    requested significance level and statistical power.
    """
    if len(paired_differences) < 2:
        return 0.0

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    if not 0 < power < 1:
        raise ValueError("power must be between 0 and 1")

    n = len(paired_differences)

    mean = sum(paired_differences) / n

    variance = sum(
        (x - mean) ** 2
        for x in paired_differences
    ) / (n - 1)

    std = variance ** 0.5
    if std < 1e-12:
        return 0.0

    z_alpha = norm.ppf(1 - alpha / 2)
    z_power = norm.ppf(power)

    return (z_alpha + z_power) * std / (n ** 0.5)