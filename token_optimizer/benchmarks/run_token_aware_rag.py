"""Phase 8 entry point — TOP-K (concatenate everything retrieved) vs
TOKEN-AWARE (pack the best-fitting chunks into a budget).

The built-in sample dataset's context is a single short paragraph — not
multi-chunk RAG output — so this script simulates a retriever with imperfect
precision: it appends a couple of DISTRACTOR chunks (pulled from other
examples' contexts, so they're real text that just isn't the answer) to each
example, the way a real vector search returns some noise alongside the right
result. The question is whether the packer spends its budget on the chunk
that actually answers the question.

Usage:
    # Offline plumbing (mock model + lexical similarity, no network/keys):
    python run_token_aware_rag.py

    # Real model + lexical similarity (no extra installs):
    LLM_PROVIDER=groq LLM_API_KEY=gsk_xxx python run_token_aware_rag.py

    # Real model + semantic similarity (pip install sentence-transformers):
    LLM_PROVIDER=groq LLM_API_KEY=gsk_xxx RELEVANCE=embedding python run_token_aware_rag.py

    # A genuinely multi-paragraph dataset instead of the synthetic distractors
    # (pip install datasets):
    DATASET=hotpot N=40 LLM_PROVIDER=groq LLM_API_KEY=gsk_xxx python run_token_aware_rag.py

    # Tune the budget:
    MAX_TOKENS=100 DISTRACTORS=3 python run_token_aware_rag.py

    # Peek at what got packed for the first example:
    SHOW=1 python run_token_aware_rag.py
"""

import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from harness.client import build_client_from_env
from harness.dataset import load_from_env
from harness.pipeline import Pipeline, identity_transform
from harness.report import write_leaderboard_entry
from harness.runner import compare, evaluate, print_summary
from optimizers.context.token_aware_rag import make_rag_packer
from optimizers.context.trim import build_relevance_from_env


def inject_distractors(dataset, n: int, rng: random.Random):
    """Simulate a retriever with imperfect precision: append `n` chunks
    pulled from OTHER examples' contexts — real text, wrong document — as if
    they'd been retrieved alongside the right one."""
    if len(dataset) < 2:
        return dataset

    out = []
    for i, ex in enumerate(dataset):
        others = [j for j in range(len(dataset)) if j != i]
        picks = rng.sample(others, min(n, len(others)))
        distractors = [dataset[j]["context"].split("\n")[0] for j in picks]
        # The retriever's own rank is unknown to us, so the right chunk isn't
        # necessarily first — shuffle so rank alone can't win this.
        chunks = [ex["context"]] + distractors
        rng.shuffle(chunks)
        out.append({**ex, "context": "\n".join(chunks)})
    return out


def maybe_show_example(dataset, relevance, max_tokens, rank_weight):
    if os.environ.get("SHOW", "0") != "1" or not dataset:
        return
    pack = make_rag_packer(relevance, max_tokens=max_tokens, rank_weight=rank_weight)
    ex = dataset[0]
    packed = pack(ex["question"], ex["context"])
    print("\n--- token-aware RAG preview (example 1) " + "-" * 15)
    print(f"Q: {ex['question']}")
    print(f"\nRETRIEVED ({len(ex['context'])} chars):\n  {ex['context']}")
    print(f"\nPACKED @ {max_tokens} tokens ({len(packed)} chars):\n  {packed}")
    print("-" * 56)


def main():
    client = build_client_from_env()
    dataset, ds_label = load_from_env()
    relevance = build_relevance_from_env()
    max_tokens = int(os.environ.get("MAX_TOKENS", "60"))
    rank_weight = float(os.environ.get("RANK_WEIGHT", "0.3"))
    n_distractors = int(os.environ.get("DISTRACTORS", "2"))

    rng = random.Random(0)
    dataset = inject_distractors(dataset, n_distractors, rng)

    print(f"client      : {client.name}")
    print(f"dataset     : {ds_label}  ({len(dataset)} examples, {n_distractors} distractor chunk(s) each)")
    print(f"relevance   : {relevance.name}")
    print(f"max_tokens  : {max_tokens}")
    print(f"rank_weight : {rank_weight}")

    maybe_show_example(dataset, relevance, max_tokens, rank_weight)

    # 1) Baseline: top-K == everything retrieved, concatenated.
    base_summary, _ = evaluate(Pipeline(client, identity_transform), dataset, verbose=False)
    print_summary("TOP-K  (every retrieved chunk, full budget)", base_summary)

    # 2) Candidate: token-aware packing, same harness, swapped transform.
    pack = make_rag_packer(relevance, max_tokens=max_tokens, rank_weight=rank_weight)
    packed_summary, _ = evaluate(Pipeline(client, pack), dataset, verbose=False)
    print_summary(f"TOKEN-AWARE  ({relevance.name}, budget={max_tokens})", packed_summary)

    # 3) The row that is the whole product.
    compare(base_summary, packed_summary, candidate_label=f"rag_pack:{relevance.name} budget={max_tokens}")

    tok_saved = 100.0 * (1 - packed_summary["avg_total_tokens"] / max(base_summary["avg_total_tokens"], 1e-9))
    write_leaderboard_entry(
        os.path.join(ROOT, "results", "token_aware_rag.json"),
        optimizer="token_aware_rag", label="Token-Aware RAG",
        tokens_saved_pct=round(tok_saved, 2),
        em_before=round(base_summary["exact_match"], 2), em_after=round(packed_summary["exact_match"], 2),
        f1_before=round(base_summary["f1"], 2), f1_after=round(packed_summary["f1"], 2),
        n=len(dataset), model=getattr(client, "model", client.name), real_model=(client.name != "mock"),
        config=f"{relevance.name}, budget={max_tokens} tok",
        relevance=relevance.name,
        token_budget=max_tokens,
    )

    if client.name == "mock":
        print(
            "\nNote: 'mock' is an offline lexical baseline, not a real model. The\n"
            "savings number is real; the quality numbers only become meaningful\n"
            "with a real model (LLM_PROVIDER=ollama or =groq)."
        )


if __name__ == "__main__":
    main()
