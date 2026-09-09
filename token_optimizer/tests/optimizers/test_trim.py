"""Tests for optimizers/context/trim.py — the context trimmer.

Two things matter here: that the trimmer keeps the sentences that actually
answer the question, and that `annotate()` (used by the web server) and
`make_trimmer()` (used by the CLI) can never disagree.
"""

import pytest
from optimizers.context.trim import (
    LexicalRelevance,
    annotate,
    make_trimmer,
    split_sentences,
)

QUESTION = "What year did the Eiffel Tower officially open?"
CONTEXT = (
    "The Eiffel Tower is a wrought-iron lattice tower in Paris. "
    "It is named after the engineer Gustave Eiffel. "
    "Construction began in 1887. "
    "The tower officially opened to the public in 1889 for the World's Fair. "
    "It was the tallest man-made structure in the world for 41 years."
)


@pytest.fixture
def relevance():
    return LexicalRelevance()


class TestSplitSentences:
    def test_splits_on_terminal_punctuation(self):
        assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]

    def test_ignores_empty_fragments(self):
        assert split_sentences("  Only one.   ") == ["Only one."]

    def test_empty_string_gives_empty_list(self):
        assert split_sentences("") == []


class TestLexicalRelevance:
    def test_scores_one_per_sentence(self, relevance):
        sentences = split_sentences(CONTEXT)
        scores = relevance.score(QUESTION, sentences)
        assert len(scores) == len(sentences)

    def test_question_words_raise_the_score(self, relevance):
        sentences = ["The tower opened in 1889.", "Bananas are yellow."]
        scores = relevance.score(QUESTION, sentences)
        assert scores[0] > scores[1]

    def test_scores_are_non_negative(self, relevance):
        scores = relevance.score(QUESTION, split_sentences(CONTEXT))
        assert all(s >= 0 for s in scores)


class TestAnnotate:
    def test_returns_every_sentence_in_original_order(self, relevance):
        ann = annotate(QUESTION, CONTEXT, 0.6, relevance)
        assert [a["text"] for a in ann] == split_sentences(CONTEXT)

    def test_keeps_the_expected_count(self, relevance):
        ann = annotate(QUESTION, CONTEXT, 0.6, relevance)
        # ceil(5 * 0.6) = 3
        assert sum(1 for a in ann if a["keep"]) == 3

    def test_never_drops_everything(self, relevance):
        ann = annotate(QUESTION, CONTEXT, 0.01, relevance)
        assert sum(1 for a in ann if a["keep"]) >= 1

    def test_keep_ratio_one_keeps_all(self, relevance):
        ann = annotate(QUESTION, CONTEXT, 1.0, relevance)
        assert all(a["keep"] for a in ann)

    def test_single_sentence_context_is_kept(self, relevance):
        ann = annotate(QUESTION, "Only one sentence here.", 0.2, relevance)
        assert len(ann) == 1 and ann[0]["keep"]

    def test_each_entry_has_text_keep_score(self, relevance):
        ann = annotate(QUESTION, CONTEXT, 0.5, relevance)
        for a in ann:
            assert set(a.keys()) == {"text", "keep", "score"}
            assert isinstance(a["keep"], bool)


class TestMakeTrimmer:
    def test_trimming_reduces_length(self, relevance):
        trim = make_trimmer(relevance, keep_ratio=0.4)
        assert len(trim(QUESTION, CONTEXT)) < len(CONTEXT)

    def test_keep_ratio_one_is_lossless(self, relevance):
        trim = make_trimmer(relevance, keep_ratio=1.0)
        assert trim(QUESTION, CONTEXT) == " ".join(split_sentences(CONTEXT))

    def test_lower_keep_ratio_never_yields_more_text(self, relevance):
        lengths = [
            len(make_trimmer(relevance, keep_ratio=r)(QUESTION, CONTEXT))
            for r in (1.0, 0.8, 0.6, 0.4, 0.2)
        ]
        assert lengths == sorted(lengths, reverse=True)

    def test_rejects_invalid_keep_ratio(self, relevance):
        with pytest.raises(ValueError):
            make_trimmer(relevance, keep_ratio=0.0)
        with pytest.raises(ValueError):
            make_trimmer(relevance, keep_ratio=1.5)

    def test_output_preserves_reading_order(self, relevance):
        trim = make_trimmer(relevance, keep_ratio=0.6)
        kept = trim(QUESTION, CONTEXT)
        positions = [CONTEXT.index(s) for s in split_sentences(kept)]
        assert positions == sorted(positions)


class TestAnswerRetention:
    """The behaviour that actually matters: don't throw away the answer."""

    @pytest.mark.parametrize("keep_ratio", [0.8, 0.6, 0.4])
    def test_answer_sentence_survives_moderate_trimming(self, relevance, keep_ratio):
        trim = make_trimmer(relevance, keep_ratio=keep_ratio)
        assert "1889" in trim(QUESTION, CONTEXT)

    def test_distractor_is_dropped_before_the_answer(self, relevance):
        """'Construction began in 1887' is a plausible-looking distractor;
        the 1889 sentence should outrank it."""
        ann = annotate(QUESTION, CONTEXT, 0.4, relevance)
        by_text = {a["text"]: a for a in ann}
        answer = next(a for t, a in by_text.items() if "1889" in t)
        distractor = next(a for t, a in by_text.items() if "1887" in t)
        assert answer["score"] > distractor["score"]


class TestCliServerParity:
    """The web server calls annotate(); the CLI calls make_trimmer().
    If these ever diverge, the demo would lie about what the engine does."""

    @pytest.mark.parametrize("keep_ratio", [0.9, 0.7, 0.5, 0.3, 0.2])
    def test_annotate_and_make_trimmer_agree(self, relevance, keep_ratio):
        via_cli = make_trimmer(relevance, keep_ratio=keep_ratio)(QUESTION, CONTEXT)
        ann = annotate(QUESTION, CONTEXT, keep_ratio, relevance)
        via_server = " ".join(a["text"] for a in ann if a["keep"])
        assert via_cli == via_server


class TestMessyPastedInput:
    """Real users paste bullet lists, newline notes, and unpunctuated blocks.

    Before the cascading splitter, all of these collapsed to a single unit —
    and a single unit can never be trimmed, so the UI silently reported 0%
    savings. These cases lock in the fallback behaviour.
    """

    @pytest.mark.parametrize("text,label", [
        ("The tower is in Paris\nIt opened in 1889\nIt is 330 metres tall",
         "newline-separated notes"),
        ("- built in 1889\n- 330 metres tall\n- located in Paris",
         "bullet list"),
        ("first item\nsecond item\nthird item\nfourth item",
         "plain lines"),
    ])
    def test_line_separated_text_is_splittable(self, relevance, text, label):
        assert len(split_sentences(text)) >= 2, f"{label} collapsed to one unit"

    def test_long_unpunctuated_block_is_chunked(self, relevance):
        block = " ".join(f"word{i}" for i in range(120))
        units = split_sentences(block)
        assert len(units) >= 2
        # chunks reassemble to the original text
        assert " ".join(units) == block

    def test_messy_input_actually_gets_trimmed(self, relevance):
        text = "The tower is in Paris\nIt opened in 1889\nIt is 330 metres tall"
        trim = make_trimmer(relevance, keep_ratio=0.5)
        assert len(trim(QUESTION, text)) < len(text)

    def test_short_fragment_is_left_alone(self, relevance):
        assert split_sentences("too short") == ["too short"]

    def test_empty_text_gives_no_units(self, relevance):
        assert split_sentences("") == []
        assert split_sentences("   ") == []

    def test_normal_sentences_still_split_on_punctuation(self, relevance):
        """The fallback must not change behaviour for well-formed text."""
        text = "One thing. Two things. Three things."
        assert split_sentences(text) == ["One thing.", "Two things.", "Three things."]

class FixedRelevance:
    name = "fixed"

    def score(self, question, sentences):
        return [0.1, 0.9, 0.8, 0.2][:len(sentences)]


class TestTokenBudgetTrimmer:
    def test_respects_token_budget(self):
        from harness.tokens import count_tokens
        from optimizers.context.trim import make_token_budget_trimmer

        context = (
            "First sentence. "
            "Second important sentence. "
            "Third useful sentence. "
            "Fourth sentence."
        )

        trimmer = make_token_budget_trimmer(
            FixedRelevance(),
            keep_ratio=0.5,
        )

        result = trimmer("question", context)

        original_tokens = count_tokens(context)
        budget = int(original_tokens * 0.5)

        assert count_tokens(result) <= budget or result == ""

    def test_preserves_original_order(self):
        from optimizers.context.trim import make_token_budget_trimmer

        context = (
            "First sentence. "
            "Second important sentence. "
            "Third useful sentence. "
            "Fourth sentence."
        )

        trimmer = make_token_budget_trimmer(
            FixedRelevance(),
            keep_ratio=0.5,
        )

        result = trimmer("question", context)

        positions = [
            context.index(sentence)
            for sentence in [
                "First sentence.",
                "Second important sentence.",
                "Third useful sentence.",
                "Fourth sentence.",
            ]
            if sentence in result
        ]

        assert positions == sorted(positions)
