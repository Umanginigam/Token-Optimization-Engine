"""Phase 7 — context deduplication.

trim.py asks "is this sentence relevant to the question?" This module asks a
different question: "have I already sent this information?" RAG retrievers
routinely return near-duplicate chunks — the same fact restated by two
different source documents, a summary paragraph that repeats a sentence from
the body, a chunk that's 90% overlap with one already retrieved. None of that
duplication makes the model's answer better; it just makes the prompt longer,
and unlike trimming it isn't even a quality/token tradeoff — a true duplicate
is pure waste with nothing to lose by dropping it.

Reuses the SAME relevance scorers as trim.py (lexical / embedding) — cosine
similarity between two texts doesn't care which one is "the question," so the
identical `.score(a, [b, c, ...])` interface works unchanged here. It also
reuses the SAME sequential-accumulate pattern as cache.py's CachingClient:
walk the sentences in order, score each one against what's ALREADY been kept,
and drop it if it's too similar to something already sent. First occurrence
wins, so reading order is preserved and the earliest (usually most complete)
phrasing of a fact is the one that survives.

    Pipeline(client, context_transform=make_deduper(relevance, threshold=0.8))

Composes with trim: dedup first collapses restated facts, then trim ranks
what's left by relevance to the question — each does a job the other can't
(trim doesn't notice two DIFFERENT-looking-but-relevant sentences saying the
same thing; dedup doesn't know which surviving fact the question needs).
"""

from typing import Callable, List

from optimizers.context.trim import split_sentences


def annotate(
    context: str,
    relevance,
    threshold: float = 0.8,
    min_sentences: int = 1,
):
    """Return the per-sentence keep/drop decision for a context.

    [{ "text": str, "keep": bool, "score": float, "duplicate_of": int|None }, ...]
    in original order. `duplicate_of` is the index of the earlier KEPT sentence
    it matched, so a caller (e.g. the web UI) can show *why* something was
    dropped. This is the single source of truth for what survives; both
    make_deduper (CLI) and the web server build on it, so they can never
    diverge — same discipline as trim.py's annotate().
    """
    sentences = split_sentences(context)
    if len(sentences) <= min_sentences:
        return [
            {"text": s, "keep": True, "score": 0.0, "duplicate_of": None}
            for s in sentences
        ]

    kept: List[int] = []  # indices into `sentences`, in the order kept
    result = []
    for i, s in enumerate(sentences):
        if kept:
            sims = relevance.score(s, [sentences[j] for j in kept])
            best = max(range(len(sims)), key=lambda k: sims[k])
            score = float(sims[best])
        else:
            score = 0.0

        if kept and score >= threshold:
            result.append(
                {"text": s, "keep": False, "score": score, "duplicate_of": kept[best]}
            )
        else:
            result.append({"text": s, "keep": True, "score": score, "duplicate_of": None})
            kept.append(i)

    return result


def make_deduper(
    relevance,
    threshold: float = 0.8,
    min_sentences: int = 1,
) -> Callable[[str, str], str]:
    """Return a context_transform(question, context) -> deduplicated_context.

    threshold: similarity above which a sentence is dropped as a near-duplicate
    of one already kept (1.0 keeps everything short of exact repeats scoring
    below 1.0 due to float precision — in practice use 0.75-0.9).
    min_sentences: skip deduplication entirely below this many sentences, so a
    short context is never touched.

    `question` is accepted but unused — deduplication looks at the context
    alone, which is what lets it plug into the exact same seam as trim.
    """
    if not (0.0 < threshold <= 1.0):
        raise ValueError("threshold must be in (0, 1]")

    def dedupe(question: str, context: str) -> str:
        sentences = split_sentences(context)
        if len(sentences) <= min_sentences:
            return context
        ann = annotate(context, relevance, threshold, min_sentences)
        return " ".join(a["text"] for a in ann if a["keep"])

    return dedupe
