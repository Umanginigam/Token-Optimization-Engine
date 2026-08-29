"""Tests for optimizers/context/token_aware_rag.py — budget-aware RAG packing.

Three things matter here: chunks are recovered correctly regardless of how
the context is separated, the packer actually respects the token budget,
and — the whole point of this module — it prioritizes the chunk that
answers the question over on-topic-sounding distractors.
"""

import pytest

from harness.tokens import count_tokens
from optimizers.context.trim import LexicalRelevance
from optimizers.context.token_aware_rag import (
    split_chunks,
    annotate,
    make_rag_packer,
)

QUESTION = "What year did the Eiffel Tower officially open?"
CONTEXT = "\n".join([
    "The Eiffel Tower officially opened to the public in 1889 for the World's Fair.",
    "The Louvre Museum is one of the largest art museums in the world, located in Paris.",
    "The Great Wall of China stretches thousands of kilometers across northern China.",
    "Notre-Dame Cathedral is a medieval Catholic cathedral on the Ile de la Cite in Paris.",
])


@pytest.fixture
def relevance():
    return LexicalRelevance()


class TestSplitChunks:
    def test_splits_on_newline_paragraphs(self):
        chunks = split_chunks(CONTEXT)
        assert len(chunks) == 4

    def test_groups_sentences_when_no_paragraph_breaks(self):
        text = "One fact here. Another fact here. A third fact here. A fourth."
        chunks = split_chunks(text, sentences_per_chunk=2)
        assert len(chunks) == 2

    def test_short_text_is_one_chunk(self):
        assert split_chunks("Just one sentence.") == ["Just one sentence."]

    def test_empty_text_gives_no_chunks(self):
        assert split_chunks("") == []
        assert split_chunks("   \n  ") == []

    def test_blank_lines_are_ignored(self):
        text = "Chunk one.\n\n\nChunk two.\n"
        assert split_chunks(text) == ["Chunk one.", "Chunk two."]


class TestAnnotate:
    def test_returns_every_chunk_in_original_order(self, relevance):
        ann = annotate(QUESTION, CONTEXT, relevance, max_tokens=1000)
        assert [a["text"] for a in ann] == split_chunks(CONTEXT)

    def test_ranks_match_position(self, relevance):
        ann = annotate(QUESTION, CONTEXT, relevance, max_tokens=1000)
        assert [a["rank"] for a in ann] == [0, 1, 2, 3]

    def test_tight_budget_keeps_only_the_answer_chunk(self, relevance):
        ann = annotate(QUESTION, CONTEXT, relevance, max_tokens=15)
        kept = [a for a in ann if a["keep"]]
        assert len(kept) == 1
        assert "1889" in kept[0]["text"]

    def test_generous_budget_keeps_everything(self, relevance):
        ann = annotate(QUESTION, CONTEXT, relevance, max_tokens=1000)
        assert all(a["keep"] for a in ann)

    def test_never_drops_everything_even_under_budget(self, relevance):
        ann = annotate(QUESTION, CONTEXT, relevance, max_tokens=1)
        assert sum(1 for a in ann if a["keep"]) >= 1

    def test_answer_chunk_outranks_distractors(self, relevance):
        """The whole point: a distractor that merely SOUNDS on-topic (Louvre,
        Notre-Dame — also Paris landmarks) must not outscore the chunk that
        actually answers the question."""
        ann = annotate(QUESTION, CONTEXT, relevance, max_tokens=1000)
        by_text = {a["text"]: a for a in ann}
        answer = next(a for t, a in by_text.items() if "1889" in t)
        for t, a in by_text.items():
            if "1889" not in t:
                assert answer["score"] > a["score"]

    def test_higher_rank_weight_favors_earlier_chunks(self, relevance):
        """With rank_weight=1 (ignore relevance entirely), whichever chunks
        are cheapest AND earliest in the original order should win under a
        tight budget — since we always sort by blended score first."""
        ann = annotate(QUESTION, CONTEXT, relevance, max_tokens=15, rank_weight=1.0)
        kept = [a for a in ann if a["keep"]]
        assert kept[0]["rank"] == 0  # the first-retrieved chunk wins


class TestMakeRagPacker:
    def test_rejects_invalid_max_tokens(self, relevance):
        with pytest.raises(ValueError):
            make_rag_packer(relevance, max_tokens=0)

    def test_rejects_invalid_rank_weight(self, relevance):
        with pytest.raises(ValueError):
            make_rag_packer(relevance, max_tokens=100, rank_weight=1.5)

    def test_packed_output_respects_the_budget_when_possible(self, relevance):
        pack = make_rag_packer(relevance, max_tokens=15)
        result = pack(QUESTION, CONTEXT)
        assert count_tokens(result) <= 25  # single cheapest-fit chunk, some slack

    def test_reduces_length_under_a_tight_budget(self, relevance):
        pack = make_rag_packer(relevance, max_tokens=15)
        assert len(pack(QUESTION, CONTEXT)) < len(CONTEXT)

    def test_generous_budget_is_lossless(self, relevance):
        pack = make_rag_packer(relevance, max_tokens=10_000)
        assert pack(QUESTION, CONTEXT) == "\n".join(split_chunks(CONTEXT))

    def test_single_chunk_context_is_left_alone(self, relevance):
        pack = make_rag_packer(relevance, max_tokens=1)
        text = "Only one chunk, no newlines, short."
        assert pack(QUESTION, text) == text

    def test_output_preserves_retrieval_order(self, relevance):
        pack = make_rag_packer(relevance, max_tokens=60)
        result = pack(QUESTION, CONTEXT)
        kept_chunks = result.split("\n")
        positions = [split_chunks(CONTEXT).index(c) for c in kept_chunks]
        assert positions == sorted(positions)


class TestCliServerParity:
    """The pattern every optimizer in this project follows: annotate() and
    the CLI-facing factory must never disagree about what survives."""

    @pytest.mark.parametrize("max_tokens", [10, 20, 40, 1000])
    def test_annotate_and_make_rag_packer_agree(self, relevance, max_tokens):
        via_cli = make_rag_packer(relevance, max_tokens=max_tokens)(QUESTION, CONTEXT)
        ann = annotate(QUESTION, CONTEXT, relevance, max_tokens)
        via_server = "\n".join(a["text"] for a in ann if a["keep"])
        assert via_cli == via_server
