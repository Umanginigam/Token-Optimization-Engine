"""Phase 5 entry point — the combined benchmark / headline pitch table.

Runs baseline, trim-only, cache-only, and cache+trim on one shared traffic
stream, and reports savings against quality WITH confidence intervals and a
significance verdict per row.

Usage:
    # Offline plumbing (mock + lexical):
    python run_bench.py

    # Real model (the run that produces your pitch table). Use a small unique
    # set with repetition so caching is exercised:
    DATASET=hotpot N=40 REQUESTS=160 REQUEST_DELAY=3 RELEVANCE=embedding \\
      THRESHOLD=0.95 KEEP_RATIO=0.5 \\
      LLM_PROVIDER=groq LLM_API_KEY=gsk_xxx python run_bench.py

    # Add a cost axis (USD per 1M tokens for your model):
    PRICE_IN=0.05 PRICE_OUT=0.08 ... python run_bench.py

Env:
    REQUESTS    traffic size (default 150). For a cache benchmark keep
                REQUESTS > N so questions repeat.
    THRESHOLD   cache similarity threshold (default 0.95 — the knee you found)
    KEEP_RATIO  trim aggressiveness (default 0.5)
    PARAPHRASE  fraction of paraphrased requests (default 0.5)
    PRICE_IN / PRICE_OUT   USD per 1M tokens, to show cost savings (default off)
    REQUEST_DELAY / MAX_RETRIES   passed through to the client (rate-limit safe)
    OUTDIR      where to write bench.csv / bench.json (default results)
"""

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harness.bench import print_benchmark, run_benchmark
from harness.client import build_client_from_env
from harness.dataset import load_from_env
from optimizers.call.cache import make_traffic
from optimizers.context.trim import build_relevance_from_env


def quality_read(best: dict, provider: str) -> str:
    """Return a quality interpretation appropriate for the model provider."""
    if provider == "mock":
        return "Quality: unavailable on mock client (F1 is not a valid quality signal here)."

    if best["significance"] == "ns":
        return f"Its F1 change ({best['f1_delta']:+.1f}) is NOT significant — quality held."

    if best["significance"] == "- real":
        return f"But it costs a REAL {best['f1_delta']:+.1f} F1 — decide if that's worth it."

    return f"And its F1 change ({best['f1_delta']:+.1f}) is a real improvement."
def main():
    dataset, ds_label = load_from_env()
    relevance = build_relevance_from_env()

    requests_n = int(os.environ.get("REQUESTS", "150"))
    paraphrase = float(os.environ.get("PARAPHRASE", "0.5"))
    threshold = float(os.environ.get("THRESHOLD", "0.95"))
    keep_ratio = float(os.environ.get("KEEP_RATIO", "0.5"))
    price_in = float(os.environ.get("PRICE_IN", "0.0"))
    price_out = float(os.environ.get("PRICE_OUT", "0.0"))
    outdir = os.environ.get("OUTDIR", "results")
    os.makedirs(outdir, exist_ok=True)

    traffic = make_traffic(dataset, n_requests=requests_n, paraphrase_rate=paraphrase)

    # Fresh client per stack so each config gets its own cache/model state.
    make_model = build_client_from_env
    sample = make_model()

    configs = [
        {"use_cache": False, "use_trim": False},                                  # baseline
        {"use_cache": False, "use_trim": True,  "keep_ratio": keep_ratio},        # trim only
        {"use_cache": True,  "use_trim": False, "cache_threshold": threshold},    # cache only
        {"use_cache": True,  "use_trim": True,                                    # cache + trim
         "cache_threshold": threshold, "keep_ratio": keep_ratio},
    ]

    priced = price_in > 0 or price_out > 0
    print(f"model     : {sample.name}")
    print(f"dataset   : {ds_label}  ({len(dataset)} unique questions)")
    print(f"traffic   : {len(traffic)} requests  (paraphrase={paraphrase})")
    print(f"relevance : {relevance.name}")
    print(f"cache thr : {threshold}   keep_ratio: {keep_ratio}   priced: {priced}")
    print("running benchmark (baseline, trim, cache, cache+trim)...")

    results = run_benchmark(
        make_model, relevance, traffic, configs,
        price_in=price_in, price_out=price_out,
    )

    print_benchmark(results, priced=priced)

    # Persist the table.
    cols = ["config", "tokens_saved_pct", "cost_saved_pct", "cache_hit_rate",
            "f1", "f1_lo", "f1_hi", "f1_delta", "f1_delta_lo", "f1_delta_hi",
            "significance"]
    csv_path = os.path.join(outdir, "bench.csv")
    json_path = os.path.join(outdir, "bench.json")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in cols})
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nwrote:\n  {csv_path}\n  {json_path}")

    # A plain-language read of the best stack.
    best = max(results, key=lambda r: r["tokens_saved_pct"])
    print("\n" + "=" * 78)
    print(" READ")
    print("=" * 78)
    print(f"  Most savings: '{best['config']}' at {best['tokens_saved_pct']:.0f}% fewer tokens.")
    print(f"  {quality_read(best, sample.name)}")

    if sample.name == "mock":
        print(
            "\nNote: 'mock' is offline — token savings and pipeline mechanics "
            "are measured,\n"
            "but quality claims require a real model."
        )

if __name__ == "__main__":
    main()