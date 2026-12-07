from harness.stats import (
    bootstrap_mean_ci,
    bootstrap_paired_delta_ci,
    minimum_detectable_effect,
    significance,
)


class TestBootstrapMeanCI:

    def test_returns_correct_point_estimate(self):
        point, low, high = bootstrap_mean_ci(
            [1.0, 2.0, 3.0],
            B=1000,
            seed=42,
        )

        assert point == 2.0
        assert low <= point <= high

    def test_constant_values_have_zero_width_ci(self):
        point, low, high = bootstrap_mean_ci(
            [5.0] * 20,
            B=1000,
            seed=42,
        )

        assert point == 5.0
        assert low == 5.0
        assert high == 5.0

    def test_empty_input(self):
        assert bootstrap_mean_ci([]) == (0.0, 0.0, 0.0)


class TestBootstrapPairedDeltaCI:

    def test_positive_delta(self):
        point, low, high = bootstrap_paired_delta_ci(
            [1.0, 1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0, 2.0],
            B=1000,
            seed=42,
        )

        assert point == 1.0
        assert low == 1.0
        assert high == 1.0

    def test_negative_delta(self):
        point, low, high = bootstrap_paired_delta_ci(
            [2.0, 2.0, 2.0, 2.0],
            [1.0, 1.0, 1.0, 1.0],
            B=1000,
            seed=42,
        )

        assert point == -1.0
        assert low == -1.0
        assert high == -1.0

    def test_mismatched_lengths(self):
        assert bootstrap_paired_delta_ci(
            [1.0, 2.0],
            [1.0],
        ) == (0.0, 0.0, 0.0)

    def test_empty_input(self):
        assert bootstrap_paired_delta_ci(
            [],
            [],
        ) == (0.0, 0.0, 0.0)


class TestSignificance:

    def test_real_improvement(self):
        assert significance(0.1, 0.5) == "+ real"

    def test_real_regression(self):
        assert significance(-0.5, -0.1) == "- real"

    def test_noise_when_interval_crosses_zero(self):
        assert significance(-0.1, 0.1) == "ns"

    def test_zero_boundary_is_not_significant(self):
        assert significance(0.0, 0.5) == "ns"
        assert significance(-0.5, 0.0) == "ns"
def test_detects_clear_regression_with_noise():
    baseline = [
        0.90, 0.88, 0.91, 0.89, 0.92,
        0.87, 0.90, 0.91, 0.89, 0.88,
    ]

    candidate = [
        0.70, 0.68, 0.71, 0.69, 0.72,
        0.67, 0.70, 0.71, 0.69, 0.68,
    ]

    delta, low, high = bootstrap_paired_delta_ci(
        baseline,
        candidate,
        B=5000,
        seed=42,
    )

    assert delta < 0
    assert high < 0
    assert significance(low, high) == "- real"


def test_detects_clear_improvement_with_noise():
    baseline = [
        0.70, 0.68, 0.71, 0.69, 0.72,
        0.67, 0.70, 0.71, 0.69, 0.68,
    ]

    candidate = [
        0.90, 0.88, 0.91, 0.89, 0.92,
        0.87, 0.90, 0.91, 0.89, 0.88,
    ]

    delta, low, high = bootstrap_paired_delta_ci(
        baseline,
        candidate,
        B=5000,
        seed=42,
    )

    assert delta > 0
    assert low > 0
    assert significance(low, high) == "+ real"


def test_does_not_call_small_change_significant():
    baseline = [
        0.80, 0.82, 0.78, 0.81, 0.79,
        0.83, 0.80, 0.81, 0.79, 0.82,
    ]

    # Sums differ by 0.01 (8.05 vs 8.06), so the mean change is small but
    # not exactly zero.
    candidate = [
        0.82, 0.81, 0.79, 0.80, 0.80,
        0.82, 0.81, 0.80, 0.80, 0.81,
    ]

    delta, low, high = bootstrap_paired_delta_ci(
        baseline,
        candidate,
        B=5000,
        seed=42,
    )

    assert delta != 0
    assert low <= 0 <= high
    assert significance(low, high) == "ns"
class TestMinimumDetectableEffect:

    def test_unknown_for_too_few_samples(self):
        assert minimum_detectable_effect([0.1]) is None
        assert minimum_detectable_effect([]) is None

    def test_mde_is_positive_for_noisy_data(self):
        baseline = [
            0.10, -0.05, 0.08, -0.02, 0.12,
            0.03, -0.07, 0.05, -0.01, 0.09,
        ]

        mde = minimum_detectable_effect(baseline)

        assert mde is not None
        assert mde > 0

    def test_more_samples_reduce_mde(self):
        baseline = [
            0.10, -0.05, 0.08, -0.02, 0.12,
            0.03, -0.07, 0.05, -0.01, 0.09,
        ]

        small_sample_mde = minimum_detectable_effect(baseline)
        large_sample_mde = minimum_detectable_effect(baseline * 10)

        assert large_sample_mde < small_sample_mde

    def test_constant_baseline_is_unknown(self):
        assert minimum_detectable_effect([0.1] * 20) is None

    def test_uses_t_not_z_at_small_n(self):
        # n=6, sd=1: (t_.975,5 + t_.80,5) / sqrt(6) = (2.5706 + 0.9195) / 2.4495
        baseline = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        sd = (6 * 0.25 / 5) ** 0.5
        expected = (2.5706 + 0.9195) * sd / 6 ** 0.5

        assert abs(minimum_detectable_effect(baseline) - expected) < 1e-3

    def test_matching_candidate_does_not_imply_zero_mde(self):
        # The old version took the spread of the differences, so a candidate
        # identical to the baseline gave MDE 0. The baseline still has spread.
        baseline = [0.2, 0.9, 0.5, 0.0, 1.0, 0.7]

        assert minimum_detectable_effect(baseline) > 0.3
