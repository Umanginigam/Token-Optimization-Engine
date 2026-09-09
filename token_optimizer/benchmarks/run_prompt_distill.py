"""Phase 6 entry point — BASELINE instructions vs DISTILLED instructions.

Unlike trim (which reshapes the context on every request), the instructions
block is fixed — so it's distilled ONCE up front, and every request in the
run then pays the smaller price. Same harness, same compare() row.

Usage:
    # Offline plumbing (mock model + heuristic distiller, no network/keys):
    python run_prompt_distill.py

    # Real model, heuristic distiller (no extra installs):
    LLM_PROVIDER=groq LLM_API_KEY=gsk_xxx python run_prompt_distill.py

    # Real model doing its OWN distillation (the genuinely clever loop):
    LLM_PROVIDER=groq LLM_API_KEY=gsk_xxx DISTILL=llm python run_prompt_distill.py

    # Tune the target size and dataset:
    TARGET_TOKENS=40 DATASET=squad N=100 LLM_PROVIDER=groq LLM_API_KEY=gsk_xxx \\
      python run_prompt_distill.py

    # Peek at the distilled instructions before running the eval:
    SHOW=1 python run_prompt_distill.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from harness.client import build_client_from_env
from harness.dataset import load_from_env
from harness.pipeline import Pipeline
from harness.report import write_leaderboard_entry
from harness.runner import compare, evaluate, print_summary
from harness.tokens import count_tokens
from optimizers.prompt.distill import (
    ORIGINAL_INSTRUCTIONS,
    build_distiller_from_env,
    build_prompt_template,
)


def maybe_show(distiller, original, distilled):
    if os.environ.get("SHOW", "0") != "1":
        return
    print("\n--- distillation preview " + "-" * 30)
    print(f"ORIGINAL  ({count_tokens(original)} tokens):\n  {original}")
    print(f"\nDISTILLED ({count_tokens(distilled)} tokens, {distiller.name}):\n  {distilled}")
    print("-" * 56)


def main():
    client = build_client_from_env()
    dataset, ds_label = load_from_env()
    distiller = build_distiller_from_env(client)
    target_tokens = int(os.environ.get("TARGET_TOKENS", "60"))

    print(f"client        : {client.name}")
    print(f"dataset       : {ds_label}  ({len(dataset)} examples)")
    print(f"distiller     : {distiller.name}")
    print(f"target_tokens : {target_tokens}")

    # Distilled ONCE, up front — this is the whole point: the cost is paid
    # a single time, not on every request the way trim/cache/routing are.
    distilled_instructions = distiller.distill(ORIGINAL_INSTRUCTIONS, target_tokens)
    maybe_show(distiller, ORIGINAL_INSTRUCTIONS, distilled_instructions)

    # 1) Baseline: full instructions on every request.
    base_template = build_prompt_template(ORIGINAL_INSTRUCTIONS)
    base_summary, _ = evaluate(
        Pipeline(client, prompt_template=base_template), dataset, verbose=False
    )
    print_summary("BASELINE  (full instructions)", base_summary)

    # 2) Candidate: distilled instructions, same harness, swapped template.
    distilled_template = build_prompt_template(distilled_instructions)
    distilled_summary, _ = evaluate(
        Pipeline(client, prompt_template=distilled_template), dataset, verbose=False
    )
    print_summary(f"DISTILLED  ({distiller.name}, target={target_tokens})", distilled_summary)

    # 3) The row that is the whole product.
    compare(base_summary, distilled_summary, candidate_label=f"distill:{distiller.name}")

    tok_saved = 100.0 * (1 - distilled_summary["avg_total_tokens"] / max(base_summary["avg_total_tokens"], 1e-9))
    write_leaderboard_entry(
        os.path.join(ROOT, "results", "prompt_distill.json"),
        optimizer="prompt_distill", label="Prompt Distillation",
        tokens_saved_pct=round(tok_saved, 2),
        em_before=round(base_summary["exact_match"], 2), em_after=round(distilled_summary["exact_match"], 2),
        f1_before=round(base_summary["f1"], 2), f1_after=round(distilled_summary["f1"], 2),
        n=len(dataset), model=getattr(client, "model", client.name), real_model=(client.name != "mock"),
        config=f"{distiller.name}, target={target_tokens} tok",
        distiller=distiller.name,
        target_tokens=target_tokens,
    )

    if client.name == "mock":
        print(
            "\nNote: 'mock' is an offline lexical baseline, not a real model. The\n"
            "savings number is real; the quality numbers only become meaningful\n"
            "with a real model (LLM_PROVIDER=ollama or =groq)."
        )


if __name__ == "__main__":
    main()
