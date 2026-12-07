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

import math
import random
from typing import List, Optional, Tuple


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


def _t_cdf(t: float, df: int) -> float:
    """Student t CDF for an integer number of degrees of freedom.

    Exact closed form (Abramowitz & Stegun 26.7.3/26.7.4), so no scipy needed.
    """
    if df < 1:
        raise ValueError("df must be >= 1")
    theta = math.atan(abs(t) / math.sqrt(df))
    c2 = math.cos(theta) ** 2
    if df % 2 == 1:
        # A = 2/pi * (theta + sin(theta) * (cos + 2/3 cos^3 + ...))
        series = 0.0
        if df > 1:
            term = math.cos(theta)
            series = term
            for k in range(3, df - 1, 2):
                term *= c2 * (k - 1) / k
                series += term
        a = 2.0 / math.pi * (theta + math.sin(theta) * series)
    else:
        # A = sin(theta) * (1 + 1/2 cos^2 + 1*3/(2*4) cos^4 + ...)
        term = 1.0
        series = 1.0
        for k in range(2, df - 1, 2):
            term *= c2 * (k - 1) / k
            series += term
        a = math.sin(theta) * series
    return 0.5 + 0.5 * a if t >= 0 else 0.5 - 0.5 * a


def t_ppf(q: float, df: int) -> float:
    """Inverse Student t CDF (quantile) by bisection on the exact CDF."""
    if not 0 < q < 1:
        raise ValueError("q must be between 0 and 1")
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        if _t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def minimum_detectable_effect(
    baseline_values: List[float],
    alpha: float = 0.05,
    power: float = 0.80,
) -> Optional[float]:
    """Estimate the minimum detectable absolute effect, or None if unknown.

    The spread comes from the BASELINE per-example metric, not from the
    candidate-minus-baseline differences. When a candidate happens to match
    the baseline on every example the differences have zero spread, which
    would otherwise report an MDE of 0 ("could have seen any loss at all") —
    exactly backwards at small n.

    Uses Student t quantiles with n-1 degrees of freedom, so it is honest at
    the small sample sizes this project runs (z values are too hopeful there).

    Returns None when the MDE cannot be known: fewer than two examples, or a
    baseline with no spread at all.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    if not 0 < power < 1:
        raise ValueError("power must be between 0 and 1")

    n = len(baseline_values)
    if n < 2:
        return None

    mean = sum(baseline_values) / n
    variance = sum((x - mean) ** 2 for x in baseline_values) / (n - 1)
    std = variance ** 0.5
    if std < 1e-12:
        return None

    df = n - 1
    t_alpha = t_ppf(1 - alpha / 2, df)
    t_power = t_ppf(power, df)

    return (t_alpha + t_power) * std / (n ** 0.5)
