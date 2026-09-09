from harness.sweep import recommend


class TestRecommend:

    def test_recommends_candidate_within_quality_budget(self):
        points = [
            {
                "keep_ratio": 0.8,
                "tokens_saved_pct": 10.0,
                "f1_delta": -0.5,
                "f1_delta_ci_low": -1.5,
                "f1_delta_ci_high": 0.5,
            }
        ]

        result = recommend(points, max_f1_drop=2.0)

        assert result["keep_ratio"] == 0.8

    def test_rejects_candidate_when_ci_exceeds_quality_budget(self):
        points = [
            {
                "keep_ratio": 0.7,
                "tokens_saved_pct": 20.0,
                "f1_delta": -1.0,
                "f1_delta_ci_low": -2.5,
                "f1_delta_ci_high": 0.2,
            }
        ]

        assert recommend(points, max_f1_drop=2.0) is None

    def test_rejects_missing_ci(self):
        points = [
            {
                "keep_ratio": 0.7,
                "tokens_saved_pct": 20.0,
                "f1_delta": -1.0,
            }
        ]

        assert recommend(points, max_f1_drop=2.0) is None

    def test_picks_highest_saving_safe_candidate(self):
        points = [
            {
                "keep_ratio": 0.8,
                "tokens_saved_pct": 10.0,
                "f1_delta": -0.5,
                "f1_delta_ci_low": -1.0,
                "f1_delta_ci_high": 0.2,
            },
            {
                "keep_ratio": 0.7,
                "tokens_saved_pct": 20.0,
                "f1_delta": -1.0,
                "f1_delta_ci_low": -1.8,
                "f1_delta_ci_high": 0.1,
            },
            {
                "keep_ratio": 0.6,
                "tokens_saved_pct": 30.0,
                "f1_delta": -2.5,
                "f1_delta_ci_low": -3.0,
                "f1_delta_ci_high": -2.0,
            },
        ]

        result = recommend(points, max_f1_drop=2.0)

        assert result["keep_ratio"] == 0.7
        assert result["tokens_saved_pct"] == 20.0

    def test_rejects_statistically_significant_regression_beyond_budget(self):
        points = [
            {
                "keep_ratio": 0.5,
                "tokens_saved_pct": 40.0,
                "f1_delta": -3.0,
                "f1_delta_ci_low": -4.0,
                "f1_delta_ci_high": -2.5,
            }
        ]

        assert recommend(points, max_f1_drop=2.0) is None
def test_checkpoint_metadata_matches():
    from harness.sweep import _same_metadata

    expected = {
        "version": 2,
        "dataset": "SQuAD (first 100)",
        "dataset_n": 100,
        "relevance": "lexical",
        "ratios": [0.9, 0.8],
        "client": "ollama",
        "provider": "ollama",
        "model": "llama3:latest",
        "seed": 42,
        "trim_mode": "token_budget",
    }

    actual = dict(expected)

    assert _same_metadata(actual, expected)


def test_checkpoint_metadata_rejects_dataset_change():
    from harness.sweep import _same_metadata

    expected = {
        "version": 2,
        "dataset": "SQuAD (first 100)",
        "dataset_n": 100,
        "relevance": "lexical",
        "ratios": [0.9, 0.8],
        "client": "ollama",
        "provider": "ollama",
        "model": "llama3:latest",
        "seed": 42,
        "trim_mode": "token_budget",
    }

    actual = dict(expected)
    actual["dataset"] = "HotpotQA (first 100)"

    assert not _same_metadata(actual, expected)


def test_checkpoint_metadata_rejects_model_change():
    from harness.sweep import _same_metadata

    expected = {
        "version": 2,
        "dataset": "SQuAD (first 100)",
        "dataset_n": 100,
        "relevance": "lexical",
        "ratios": [0.9, 0.8],
        "client": "ollama",
        "provider": "ollama",
        "model": "llama3:latest",
        "seed": 42,
        "trim_mode": "token_budget",
    }

    actual = dict(expected)
    actual["model"] = "different-model"

    assert not _same_metadata(actual, expected)
def test_ci_for_rows_returns_mde():
    from harness.sweep import _ci_for_rows

    base_rows = [
        {"f1": 0.90},
        {"f1": 0.88},
        {"f1": 0.91},
        {"f1": 0.89},
        {"f1": 0.92},
        {"f1": 0.87},
        {"f1": 0.90},
        {"f1": 0.91},
        {"f1": 0.89},
        {"f1": 0.88},
    ]

    candidate_rows = [
    {"f1": 0.70},
    {"f1": 0.69},
    {"f1": 0.73},
    {"f1": 0.67},
    {"f1": 0.71},
    {"f1": 0.65},
    {"f1": 0.72},
    {"f1": 0.68},
    {"f1": 0.70},
    {"f1": 0.69},
]

    (delta, low, high), mde = _ci_for_rows(
        base_rows,
        candidate_rows,
    )

    assert delta < 0
    assert high < 0
    assert mde > 0