"""Phase 5 — the benchmark that produces the headline table.

Runs each configuration (baseline, trim, cache, cache+trim, ...) on the SAME
traffic stream, then reports for each:
  - token savings vs baseline
  - cost savings vs baseline (when prices are set)
  - cache hit rate
  - F1 with a bootstrap confidence band
  - F1 delta vs baseline with a PAIRED band + a significance verdict

F1 is computed internally on the normalized [0, 1] scale and reported here
as percentage points [0, 100]. F1 deltas and confidence intervals use the
same reported percentage-point scale.

The significance verdict is the point: it stops a noisy delta from masquerading
as a recommendation. "trim: -1.3 F1 (ns)" reads very differently from
"-1.3 F1 (real)".
"""

from typing import Callable, Dict, List

from composition.stack import build_stack

from .runner import evaluate
from .stats import bootstrap_mean_ci, bootstrap_paired_delta_ci, significance


def _run_one(make_model, relevance, traffic, cfg, price_in, price_out):
    pipe, label = build_stack(
        make_model, relevance,
        use_cache=cfg.get("use_cache", False),
        cache_threshold=cfg.get("cache_threshold", 0.95),
        use_trim=cfg.get("use_trim", False),
        keep_ratio=cfg.get("keep_ratio", 0.5),
        price_in=price_in, price_out=price_out,
    )
    summary, rows = evaluate(pipe, traffic, verbose=False)
    f1s = [r["f1"] for r in rows]
    return label, summary, f1s


def run_benchmark(
    make_model: Callable[[], object],
    relevance,
    traffic: List[Dict],
    configs: List[Dict],
    price_in: float = 0.0,
    price_out: float = 0.0,
    B: int = 1000,
) -> List[Dict]:
    """configs[0] is treated as the baseline. Returns one result dict per config."""
    # Baseline first — everything else is measured against it.
    base_label, base_summary, base_f1 = _run_one(
        make_model, relevance, traffic, configs[0], price_in, price_out
    )
    base_avg_tok = base_summary["avg_total_tokens"] or 1e-9
    base_cost = base_summary["total_cost"]

    out: List[Dict] = []

    def make_row(label, summary, f1s, is_base):
        f1_pt, f1_lo, f1_hi = bootstrap_mean_ci(f1s, B=B)
        if is_base:
            d_pt, d_lo, d_hi, sig = 0.0, 0.0, 0.0, "base"
        else:
            d_pt, d_lo, d_hi = bootstrap_paired_delta_ci(base_f1, f1s, B=B)
            sig = significance(d_lo, d_hi)

        
        f1_pt *= 100.0
        f1_lo *= 100.0
        f1_hi *= 100.0
        d_pt *= 100.0
        d_lo *= 100.0
        d_hi *= 100.0
        tok_saved = 100.0 * (1 - summary["avg_total_tokens"] / base_avg_tok)
        cost_saved = (100.0 * (1 - summary["total_cost"] / base_cost)) if base_cost > 0 else 0.0
        return {
            "config": label,
            "tokens_saved_pct": tok_saved,
            "cost_saved_pct": cost_saved,
            "cache_hit_rate": summary.get("cache_hit_rate", 0.0),
            "f1": f1_pt,
            "f1_lo": f1_lo,
            "f1_hi": f1_hi,
            "f1_delta": d_pt,
            "f1_delta_lo": d_lo,
            "f1_delta_hi": d_hi,
            "significance": sig,
        }

    out.append(make_row(base_label, base_summary, base_f1, True))

    for cfg in configs[1:]:
        label, summary, f1s = _run_one(make_model, relevance, traffic, cfg, price_in, price_out)
        out.append(make_row(label, summary, f1s, False))

    return out


def print_benchmark(results: List[Dict], priced: bool) -> None:
    print("\n" + "=" * 78)
    print(" PHASE 5 BENCHMARK  —  savings vs quality, with confidence")
    print("=" * 78)
    header = f"{'config':>12} | {'tok-':>6} |"
    if priced:
        header += f" {'cost-':>6} |"
    header += f" {'hit%':>5} | {'F1 (95% CI)':>20} | {'F1 delta (95% CI)':>22} | sig"
    print(header)
    print("-" * len(header))
    for r in results:
        f1_ci = f"{r['f1']:.1f} [{r['f1_lo']:.1f},{r['f1_hi']:.1f}]"
        if r["significance"] == "base":
            d_ci = "(baseline)"
        else:
            d_ci = f"{r['f1_delta']:+.1f} [{r['f1_delta_lo']:+.1f},{r['f1_delta_hi']:+.1f}]"
        line = f"{r['config']:>12} | {r['tokens_saved_pct']:>5.1f}% |"
        if priced:
            line += f" {r['cost_saved_pct']:>5.1f}% |"
        line += f" {r['cache_hit_rate']:>4.0f}% | {f1_ci:>20} | {d_ci:>22} | {r['significance']}"
        print(line)
    print("-" * len(header))
    print("sig: '+ real' / '- real' = CI excludes 0 (trust it).  "
          "'ns' = CI spans 0 (noise).")