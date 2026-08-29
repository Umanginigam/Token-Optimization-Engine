"""Run the conversation compression benchmark — all 4 strategies side by side.

Usage:
    # Offline (mock model, instant):
    python run_history.py

    # Real model:
    LLM_PROVIDER=groq LLM_API_KEY=gsk_xxx REQUEST_DELAY=3 python run_history.py

    # Control conversation shape:
    CONVS=20 MIN_TURNS=10 MAX_TURNS=30 python run_history.py

    # Single strategy deep-dive:
    STRATEGY=adaptive TOKEN_BUDGET=4096 python run_history.py

Env:
    CONVS        number of synthetic conversations (default 10)
    MIN_TURNS    minimum turns per conversation (default 8)
    MAX_TURNS    maximum turns per conversation (default 24)
    STRATEGY     run just one strategy: sliding_window | window_summary |
                 turn_relevance | adaptive  (default: run all four)
    WINDOW       sliding window size (default 6)
    TOKEN_BUDGET token limit for adaptive strategy (default 4096)
    GROWTH       if "1", print the token growth curve for the first conversation
"""

import os

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harness.client import build_client_from_env
from harness.conversation import generate_conversations
from harness.conv_eval import (
    evaluate_compression,
    print_comparison,
    print_growth_curve,
)


STRATEGY_CONFIGS = {
    "sliding_window":  lambda: dict(window=int(os.environ.get("WINDOW", "6"))),
    "window_summary":  lambda: dict(window=int(os.environ.get("WINDOW", "6")),
                                     max_summary_tokens=200),
    "turn_relevance":  lambda: dict(keep_ratio=0.5, min_turns=2),
    "adaptive":        lambda: dict(max_total_tokens=int(os.environ.get("TOKEN_BUDGET", "4096")),
                                     min_recent=4, recency_weight=0.3),
}


def main():
    client = build_client_from_env()
    n_convs = int(os.environ.get("CONVS", "10"))
    min_t = int(os.environ.get("MIN_TURNS", "8"))
    max_t = int(os.environ.get("MAX_TURNS", "24"))
    show_growth = os.environ.get("GROWTH", "0") == "1"

    convs = generate_conversations(n=n_convs, min_turns=min_t, max_turns=max_t)

    avg_turns = sum(len(c.turns) for c in convs) / len(convs)
    avg_tokens = sum(c.total_tokens for c in convs) / len(convs)
    print(f"client  : {client.name}")
    print(f"convs   : {len(convs)} conversations")
    print(f"turns   : {min_t}–{max_t} (avg {avg_turns:.0f})")
    print(f"tokens  : avg {avg_tokens:.0f} per conversation (full history)")

    if show_growth:
        print_growth_curve(convs[0])
        print()

    single = os.environ.get("STRATEGY")
    if single:
        names = [single]
    else:
        names = list(STRATEGY_CONFIGS.keys())

    results = []
    for name in names:
        if name not in STRATEGY_CONFIGS:
            print(f"Unknown strategy: {name!r}")
            continue
        kwargs = STRATEGY_CONFIGS[name]()
        print(f"\n--- {name} ({kwargs}) ---")
        summary, _rows = evaluate_compression(
            client, convs, strategy_name=name, strategy_kwargs=kwargs
        )
        results.append(summary)

    if len(results) > 1:
        print_comparison(results)

    if client.name == "mock":
        print(
            "\nNote: 'mock' is offline — token savings are real but F1 only\n"
            "becomes meaningful with a real model (LLM_PROVIDER=groq)."
        )


if __name__ == "__main__":
    main()