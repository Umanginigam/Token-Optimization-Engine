"""Phase 8 — token-aware RAG retrieval.

A typical RAG pipeline retrieves "top K chunks" and concatenates ALL of them
into the prompt, however many tokens that costs. K is the wrong knob — it's a
proxy for what you actually want, which is "the most useful information that
fits in my token budget." A retriever with imperfect precision returns some
noise alongside the right chunk; concatenating everything sends the noise
too, at full price.

This is the Adaptive strategy from history.py, applied to a different unit.
There it packs conversation TURNS into a token budget, blending relevance to
the question with recency (a turn close to "now" is trusted more). Here it
packs RAG CHUNKS into a token budget, blending relevance with the retriever's
own RANK (a chunk a vector search ranked #1 is trusted more than #20 — rank
plays the role recency played for turns). Same algorithm, different axis:

    Pipeline(client, context_transform=make_rag_packer(relevance, max_tokens=200))

Chunks are recovered from the context string via `split_chunks` (paragraph
boundaries if present — exactly how HotpotQA's multi-paragraph contexts look
after concatenation — otherwise grouped sentences, so this still does
something useful on a single-paragraph context).
"""

from typing import Callable, List

from harness.tokens import count_tokens

from optimizers.context.trim import split_sentences

# Fallback grouping size when the context has no paragraph boundaries to
# chunk on (a single blob of text, not pre-separated retrieval results).
SENTENCES_PER_CHUNK = 2


def split_chunks(text: str, sentences_per_chunk: int = SENTENCES_PER_CHUNK) -> List[str]:
    """Recover retrieval-sized chunks from a context string.

    Cascades like trim.py's split_sentences, but one level coarser:
      1. paragraphs — blank-line or newline separated (how multi-document
         RAG context actually looks once the chunks are concatenated)
      2. grouped sentences — `sentences_per_chunk` sentences per group, for
         a single unbroken paragraph with no chunk boundaries at all
      3. the whole text as one chunk, if it's too short to split further
    """
    text = (text or "").strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    if len(paragraphs) >= 2:
        return paragraphs

    sentences = split_sentences(text)
    if len(sentences) >= 2:
        return [
            " ".join(sentences[i:i + sentences_per_chunk])
            for i in range(0, len(sentences), sentences_per_chunk)
        ]

    return [text]


def _normalize(scores: List[float]) -> List[float]:
    """Min-max scale to [0, 1] before blending with rank.

    Relevance scores from a scorer like LexicalRelevance are often sparse —
    "0.0, 0.0, 0.25" over a handful of chunks isn't unusual when only one
    chunk shares vocabulary with the question. Blended RAW against a rank
    signal that's always a clean 0..1, that near-zero relevance gets
    swamped and rank wins even when it's picking the wrong chunk. Scaling
    the best-of-these-chunks score up to 1.0 keeps the two signals
    comparable regardless of how sparse the raw similarity is.
    """
    if not scores:
        return scores
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-9:
        return [0.5] * len(scores)  # all equally (un)informative — don't let this swing the blend
    return [(s - lo) / (hi - lo) for s in scores]


def annotate(
    question: str,
    context: str,
    relevance,
    max_tokens: int,
    rank_weight: float = 0.3,
):
    """Return the per-chunk keep/drop decision for a context.

    [{ "text": str, "keep": bool, "rank": int, "score": float }, ...] in
    ORIGINAL retrieval order. `rank` is the chunk's position as retrieved
    (0 = the retriever's top result); `score` is the blended
    relevance+rank score used to decide what fits. Single source of truth
    for both make_rag_packer (CLI) and a server endpoint, same discipline
    as trim.py / dedup.py.
    """
    chunks = split_chunks(context)
    if not chunks:
        return []

    rel_scores = _normalize(relevance.score(question, chunks))
    n = len(chunks)

    scored = []
    for i, c in enumerate(chunks):
        # 1.0 for the retriever's top-ranked chunk, decaying to 0.0 for the
        # last — the "trust the retriever's own ordering, somewhat" signal.
        rank_score = 1.0 - (i / max(1, n - 1))
        blend = (1 - rank_weight) * rel_scores[i] + rank_weight * rank_score
        scored.append((blend, i))

    order = sorted(scored, key=lambda x: x[0], reverse=True)

    kept = set()
    used = 0
    for blend, i in order:
        cost = count_tokens(chunks[i])
        if not kept or used + cost <= max_tokens:
            kept.add(i)
            used += cost

    score_by_idx = {i: blend for blend, i in scored}
    return [
        {"text": chunks[i], "keep": i in kept, "rank": i, "score": float(score_by_idx[i])}
        for i in range(n)
    ]


def make_rag_packer(
    relevance,
    max_tokens: int = 200,
    rank_weight: float = 0.3,
) -> Callable[[str, str], str]:
    """Return a context_transform(question, context) -> best-fitting chunks.

    max_tokens:  the hard budget the packed chunks must fit under. At least
                 one chunk always survives, even if it alone exceeds budget —
                 same "never return nothing" guarantee as trim/dedup.
    rank_weight: how much to trust the retriever's own ordering vs re-scored
                 relevance (0 = ignore rank entirely, 1 = ignore relevance
                 and just keep the first chunks that fit).
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if not (0.0 <= rank_weight <= 1.0):
        raise ValueError("rank_weight must be in [0, 1]")

    def pack(question: str, context: str) -> str:
        chunks = split_chunks(context)
        if len(chunks) <= 1:
            return context
        ann = annotate(question, context, relevance, max_tokens, rank_weight)
        return "\n".join(a["text"] for a in ann if a["keep"])

    return pack
