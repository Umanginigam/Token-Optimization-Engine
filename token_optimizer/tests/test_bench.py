import pytest
from harness.bench import run_benchmark


class DummyRelevance:
    name = "lexical"


def test_benchmark_reports_f1_on_0_to_100_scale(monkeypatch):
    """Reported F1 and deltas use percentage points, not [0, 1]."""

    def fake_run_one(make_model, relevance, traffic, cfg, price_in, price_out):
        if cfg.get("use_trim"):
            return "trim", {
                "avg_total_tokens": 80,
                "total_cost": 0,
                "cache_hit_rate": 0,
            }, [0.85, 0.90]

        return "baseline", {
            "avg_total_tokens": 100,
            "total_cost": 0,
            "cache_hit_rate": 0,
        }, [0.90, 0.90]

    monkeypatch.setattr("harness.bench._run_one", fake_run_one)

    results = run_benchmark(
        make_model=lambda: object(),
        relevance=DummyRelevance(),
        traffic=[{"question": "q"}],
        configs=[
            {"use_cache": False, "use_trim": False},
            {"use_cache": False, "use_trim": True},
        ],
        B=200,
    )

    baseline = results[0]
    trim = results[1]

    assert baseline["f1"] == 90.0
    assert trim["f1"] == 87.5
    assert trim["f1_delta"] == pytest.approx(-2.5)

    # Reported values must be percentage points, not normalized [0, 1].
    assert baseline["f1"] > 1.0
    assert trim["f1"] > 1.0
    assert trim["f1_delta"] < -1.0