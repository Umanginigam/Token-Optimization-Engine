"""Conversation compression evaluation — the measurement loop.

Same principle as the document trimmer eval: run the model with full history,
run it with compressed history, compare answers. The difference is that here
the "context" is the conversation history, and the "question" is the latest
user message.

For each conversation, we evaluate at the LAST user turn: "Given the history
up to this point, does the model answer the same with compressed history?"

Quality metric: we compare the compressed-history answer against the
full-history answer (treated as "gold"), using the same F1 scorer. This is
a weaker guarantee than comparing against a human-labeled answer, but it's
what you can measure without labeled multi-turn data, and it's what matters
in practice: "did the answer change?"
"""

from typing import Dict, List, Tuple

from .client import LLMClient
from optimizers.context.history import build_compressor
from .conversation import Conversation, Turn, build_prompt, token_profile
from .scoring import f1_score
from .tokens import count_tokens


def evaluate_compression(
    client: LLMClient,
    conversations: List[Conversation],
    strategy_name: str = "sliding_window",
    strategy_kwargs: dict = None,
    verbose: bool = True,
) -> Tuple[Dict, List[Dict]]:
    """Run full-history vs compressed-history on each conversation.

    Returns (summary, per_conversation_rows).
    """
    compressor = build_compressor(strategy_name, **(strategy_kwargs or {}))
    rows = []

    for ci, conv in enumerate(conversations):
        # Find the last user turn — that's the question we evaluate on.
        last_user_idx = None
        for i in range(len(conv.turns) - 1, -1, -1):
            if conv.turns[i].role == "user":
                last_user_idx = i
                break
        if last_user_idx is None:
            continue

        question = conv.turns[last_user_idx].content
        history = conv.turns[:last_user_idx]

        # Full history prompt.
        full_prompt = build_prompt(conv.system, history, question)
        full_result = client.generate(full_prompt, meta={"question": question})
        full_answer = (full_result.text or "").strip()
        full_tokens = full_result.prompt_tokens

        # Compressed history prompt.
        comp_system, comp_history = compressor.compress(
            conv.system, history, question
        )
        comp_prompt = build_prompt(comp_system, comp_history, question)
        comp_result = client.generate(comp_prompt, meta={"question": question})
        comp_answer = (comp_result.text or "").strip()
        comp_tokens = comp_result.prompt_tokens

        # Quality: F1 between full-history answer and compressed-history answer.
        f1 = f1_score(comp_answer, full_answer) if full_answer else 1.0

        tokens_saved = max(0, full_tokens - comp_tokens)
        saved_pct = (100.0 * tokens_saved / full_tokens) if full_tokens else 0.0

        row = {
            "conversation": ci,
            "n_turns": len(conv.turns),
            "question": question,
            "full_tokens": full_tokens,
            "comp_tokens": comp_tokens,
            "tokens_saved": tokens_saved,
            "saved_pct": saved_pct,
            "f1": f1,
            "full_answer": full_answer[:100],
            "comp_answer": comp_answer[:100],
        }
        rows.append(row)

        if verbose:
            mark = "OK " if f1 > 0.8 else ("~  " if f1 > 0 else "X  ")
            print(
                f"  [{ci+1:>2}] {mark} turns={len(conv.turns):>2}  "
                f"tok={full_tokens:>5}→{comp_tokens:>5}  "
                f"saved={saved_pct:>5.1f}%  f1={f1:.2f}"
            )

    n = len(rows) or 1
    summary = {
        "strategy": f"{strategy_name}",
        "n": len(rows),
        "avg_full_tokens": sum(r["full_tokens"] for r in rows) / n,
        "avg_comp_tokens": sum(r["comp_tokens"] for r in rows) / n,
        "avg_saved_pct": sum(r["saved_pct"] for r in rows) / n,
        "avg_f1": sum(r["f1"] for r in rows) / n,
        "min_f1": min((r["f1"] for r in rows), default=0),
    }
    return summary, rows


def print_comparison(results: List[Dict]) -> None:
    """Print all strategies side by side — the conversation version of the
    Phase 5 benchmark table."""
    line = "=" * 68
    print("\n" + line)
    print(" CONVERSATION COMPRESSION BENCHMARK")
    print(line)
    print(f"{'strategy':>18} | {'avg tokens':>10} | {'saved %':>8} | {'avg F1':>7} | {'min F1':>7}")
    print("-" * 68)
    for r in results:
        print(
            f"{r['strategy']:>18} | {r['avg_comp_tokens']:>10.0f} | "
            f"{r['avg_saved_pct']:>7.1f}% | {r['avg_f1']:>7.2f} | {r['min_f1']:>7.2f}"
        )
    print("-" * 68)
    if len(results) > 1:
        best = max(results, key=lambda r: r["avg_saved_pct"])
        print(f"\n  Best savings: '{best['strategy']}' at {best['avg_saved_pct']:.0f}% fewer tokens,")
        print(f"  avg F1 vs full-history answer = {best['avg_f1']:.2f}")


def print_growth_curve(conv: Conversation) -> None:
    """Print the token growth curve for one conversation — makes the problem
    visceral. 'By turn 15, 95% of your tokens are history.'"""
    profile = token_profile(conv)
    print(f"\n  Token growth across {len(profile)} turns:")
    print(f"  {'turn':>5} | {'role':>5} | {'total':>6} | {'new':>5} | {'history%':>8}")
    print("  " + "-" * 44)
    for p in profile:
        bar = "█" * min(40, int(p["pct_history"] / 2.5))
        print(
            f"  {p['turn']:>5} | {p['role'][:5]:>5} | {p['total_tokens']:>6} | "
            f"{p['new_tokens']:>5} | {p['pct_history']:>7.1f}% {bar}"
        )