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
                "f1_mde": 1.5,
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
                "f1_mde": 1.5,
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
                "f1_mde": 1.5,
            },
            {
                "keep_ratio": 0.7,
                "tokens_saved_pct": 20.0,
                "f1_delta": -1.0,
                "f1_delta_ci_low": -1.8,
                "f1_delta_ci_high": 0.1,
                "f1_mde": 1.5,
            },
            {
                "keep_ratio": 0.6,
                "tokens_saved_pct": 30.0,
                "f1_delta": -2.5,
                "f1_delta_ci_low": -3.0,
                "f1_delta_ci_high": -2.0,
                "f1_mde": 1.5,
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
                "f1_mde": 1.5,
            }
        ]

        assert recommend(points, max_f1_drop=2.0) is None

    def test_rejects_unknown_mde(self):
        # The old failure: a candidate identical to the baseline gets [0, 0]
        # and was recommended as certainly safe at n=6.
        points = [
            {
                "keep_ratio": 0.5,
                "tokens_saved_pct": 30.0,
                "f1_delta": 0.0,
                "f1_delta_ci_low": 0.0,
                "f1_delta_ci_high": 0.0,
                "f1_mde": None,
            }
        ]

        assert recommend(points, max_f1_drop=2.0) is None

    def test_rejects_missing_mde_field(self):
        points = [
            {
                "keep_ratio": 0.5,
                "tokens_saved_pct": 30.0,
                "f1_delta": 0.0,
                "f1_delta_ci_low": 0.0,
                "f1_delta_ci_high": 0.0,
            }
        ]

        assert recommend(points, max_f1_drop=2.0) is None

    def test_rejects_underpowered_point_even_with_clean_interval(self):
        points = [
            {
                "keep_ratio": 0.2,
                "tokens_saved_pct": 28.0,
                "f1_delta": 3.0,
                "f1_delta_ci_low": 0.0,
                "f1_delta_ci_high": 9.1,
                "f1_mde": 14.1,
            }
        ]

        assert recommend(points, max_f1_drop=2.0) is None

    def test_prefers_powered_point_over_bigger_underpowered_one(self):
        points = [
            {
                "keep_ratio": 0.8,
                "tokens_saved_pct": 10.0,
                "f1_delta": 0.0,
                "f1_delta_ci_low": -0.5,
                "f1_delta_ci_high": 0.5,
                "f1_mde": 1.0,
            },
            {
                "keep_ratio": 0.3,
                "tokens_saved_pct": 40.0,
                "f1_delta": 0.0,
                "f1_delta_ci_low": -0.5,
                "f1_delta_ci_high": 0.5,
                "f1_mde": 5.0,
            },
        ]

        assert recommend(points, max_f1_drop=2.0)["keep_ratio"] == 0.8


class TestRejectionReason:

    def test_reasons(self):
        from harness.sweep import rejection_reason

        ok = {"f1_delta_ci_low": -1.0, "f1_delta_ci_high": 1.0, "f1_mde": 1.5}
        assert rejection_reason(ok, 2.0) is None
        assert "interval" in rejection_reason({}, 2.0)
        assert "below" in rejection_reason({**ok, "f1_delta_ci_low": -3.0}, 2.0)
        assert "MDE unknown" in rejection_reason({**ok, "f1_mde": None}, 2.0)
        assert "underpowered" in rejection_reason({**ok, "f1_mde": 2.5}, 2.0)


def test_checkpoint_metadata_matches():
    from harness.sweep import _same_metadata

    expected = {
        "version": 3,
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
        "version": 3,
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
        "version": 3,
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


def test_refuses_to_resume_old_version_checkpoint(tmp_path):
    """A v2 checkpoint holds the old difference-based MDE (could be 0.0)."""
    import json

    import pytest
    from harness.sweep import CHECKPOINT_VERSION, _load_checkpoint

    assert CHECKPOINT_VERSION == 3

    meta = {
        "type": "meta",
        "version": 3,
        "dataset": "built-in sample",
        "dataset_n": 6,
        "relevance": "lexical",
        "ratios": [0.5],
        "client": "mock",
        "provider": "mock",
        "model": None,
        "seed": 42,
        "trim_mode": "sentence",
    }
    old = {**meta, "version": 2}
    (tmp_path / "checkpoint.jsonl").write_text(
        json.dumps(old) + "\n"
        + json.dumps({"type": "point", "label": "kr_0.5000", "f1_mde": 0.0}) + "\n"
    )

    with pytest.raises(RuntimeError, match="does not match"):
        _load_checkpoint(str(tmp_path), meta)

    # The same file with the current version resumes fine.
    (tmp_path / "checkpoint.jsonl").write_text(json.dumps(meta) + "\n")
    assert _load_checkpoint(str(tmp_path), meta) == {}
