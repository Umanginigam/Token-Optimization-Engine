"""Phase 7 entry point — BASELINE vs DEDUPLICATED, with the savings-vs-quality row.

The built-in sample dataset has no duplicate sentences by design (it's meant
for trim), so this script injects a synthetic near-duplicate into each
example's context — a paraphrased restatement of one existing sentence — to
demonstrate the mechanism the way real RAG traffic actually produces it:
two retrieved chunks restating the same fact in different words.

Usage:
    # Offline plumbing (mock model + lexical similarity, no network/keys):
    python run_dedup.py

    # Real model + lexical similarity (no extra installs):
    LLM_PROVIDER=groq LLM_API_KEY=gsk_xxx python run_dedup.py

    # Real model + semantic similarity (pip install sentence-transformers):
    LLM_PROVIDER=groq LLM_API_KEY=gsk_xxx RELEVANCE=embedding python run_dedup.py

    # Tune aggressiveness and dataset:
    THRESHOLD=0.7 DATASET=squad N=100 LLM_PROVIDER=groq LLM_API_KEY=gsk_xxx \\
      python run_dedup.py

    # Peek at what got deduplicated for the first example:
    SHOW=1 python run_dedup.py
"""

import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from harness.client import build_client_from_env
from harness.dataset import load_from_env
from harness.pipeline import Pipeline, identity_transform
from harness.report import write_leaderboard_entry
from harness.runner import compare, evaluate, print_summary
from optimizers.context.dedup import make_deduper
from optimizers.context.trim import build_relevance_from_env, split_sentences

# Light surface rewrite of a sentence — same fact, different words. This is
# what makes it a REAL test of similarity scoring rather than exact-string
# matching: a naive "drop identical lines" pass would miss every one of these.
_REWRITES = [
    (r"\bis\b", "remains"),
    (r"\bwas\b", "had been"),
    (r"\blocated in\b", "situated in"),
    (r"\bnamed after\b", "called in honor of"),
    (r"\bofficially opened\b", "was formally unveiled"),
    (r"\bopened\b", "was unveiled"),
    (r"\bbuilt\b", "constructed"),
    (r"\bdiscovered\b", "found"),
    (r"\bwrote\b", "authored"),
    (r"\blargest\b", "biggest"),
    (r"\btallest\b", "highest"),
]


def _paraphrase(sentence: str, rng: random.Random) -> str:
    s = sentence
    for pat, repl in _REWRITES:
        if re.search(pat, s):
            return re.sub(pat, repl, s, count=1)
    # None of the known vocabulary matched — fall back to a generic
    # discourse-marker restatement, still the same information, still a
    # different surface form (real duplicate chunks look like this too).
    stripped = s.rstrip(".!?")
    if not stripped:
        return s
    return f"In other words, {stripped[0].lower()}{stripped[1:]}."


def inject_duplicate(context: str, rng: random.Random) -> str:
    """Append a paraphrased restatement of one existing sentence."""
    sentences = split_sentences(context)
    if not sentences:
        return context
    pick = rng.choice(sentences)
    return context + " " + _paraphrase(pick, rng)


def maybe_show_example(dataset, relevance, threshold):
    """dataset here already has the injected duplicate — see main(). Preview
    just shows what dedupe() does to it, it doesn't inject anything itself."""
    if os.environ.get("SHOW", "0") != "1" or not dataset:
        return
    dedupe = make_deduper(relevance, threshold=threshold)
    ex = dataset[0]
    deduped = dedupe(ex["question"], ex["context"])
    print("\n--- dedup preview (example 1) " + "-" * 26)
    print(f"Q: {ex['question']}")
    print(f"\nWITH INJECTED DUPLICATE ({len(ex['context'])} chars):\n  {ex['context']}")
    print(f"\nDEDUPLICATED ({len(deduped)} chars):\n  {deduped}")
    print("-" * 56)


def main():
    client = build_client_from_env()
    dataset, ds_label = load_from_env()
    relevance = build_relevance_from_env()
    threshold = float(os.environ.get("THRESHOLD", "0.8"))

    rng = random.Random(0)
    dataset = [
        {**ex, "context": inject_duplicate(ex["context"], rng)} for ex in dataset
    ]

    print(f"client    : {client.name}")
    print(f"dataset   : {ds_label}  ({len(dataset)} examples, each with 1 injected near-duplicate)")
    print(f"relevance : {relevance.name}")
    print(f"threshold : {threshold}")

    maybe_show_example(dataset, relevance, threshold)

    # 1) Baseline: full context, duplicate included.
    base_summary, _ = evaluate(Pipeline(client, identity_transform), dataset, verbose=False)
    print_summary("BASELINE  (context with duplicate)", base_summary)

    # 2) Candidate: deduplicated context, same harness, swapped transform.
    dedupe = make_deduper(relevance, threshold=threshold)
    dedup_summary, _ = evaluate(Pipeline(client, dedupe), dataset, verbose=False)
    print_summary(f"DEDUPLICATED  ({relevance.name}, threshold={threshold})", dedup_summary)

    # 3) The row that is the whole product.
    compare(base_summary, dedup_summary, candidate_label=f"dedup:{relevance.name} thr={threshold}")

    tok_saved = 100.0 * (1 - dedup_summary["avg_total_tokens"] / max(base_summary["avg_total_tokens"], 1e-9))
    write_leaderboard_entry(
        os.path.join(ROOT, "results", "dedup.json"),
        optimizer="dedup", label="Context Dedup",
        tokens_saved_pct=round(tok_saved, 2),
        em_before=round(base_summary["exact_match"], 2), em_after=round(dedup_summary["exact_match"], 2),
        f1_before=round(base_summary["f1"], 2), f1_after=round(dedup_summary["f1"], 2),
        n=len(dataset), model=getattr(client, "model", client.name), real_model=(client.name != "mock"),
        config=f"{relevance.name}, threshold={threshold}",
        relevance=relevance.name,
        threshold=threshold,
        measurement_type="synthetic_mechanism_test",
    )

    if client.name == "mock":
        print(
            "\nNote: 'mock' is an offline lexical baseline, not a real model. The\n"
            "savings number is real; the quality numbers only become meaningful\n"
            "with a real model (LLM_PROVIDER=ollama or =groq)."
        )


if __name__ == "__main__":
    main()
