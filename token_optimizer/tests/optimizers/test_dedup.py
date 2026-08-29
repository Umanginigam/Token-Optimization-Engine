"""Tests for optimizers/context/dedup.py — the context deduplicator.

Two things matter here: that a clear near-duplicate sentence actually gets
dropped in favor of the earlier one, and that `annotate()` (used by the web
server) and `make_deduper()` (used by the CLI) can never disagree — same
discipline as test_trim.py.
"""

import pytest

from optimizers.context.trim import LexicalRelevance, split_sentences
from optimizers.context.dedup import annotate, make_deduper

CONTEXT = (
    "The Eiffel Tower is located in Paris, France. "
    "It is named after the engineer Gustave Eiffel. "
    "The Eiffel Tower is located in Paris. "
    "The tower was completed in 1889. "
    "The tower was finished in 1889. "
    "It was the tallest man-made structure in the world for 41 years."
)


@pytest.fixture
def relevance():
    return LexicalRelevance()


class TestAnnotate:
    def test_returns_every_sentence_in_original_order(self, relevance):
        ann = annotate(CONTEXT, relevance, threshold=0.8)
        assert [a["text"] for a in ann] == split_sentences(CONTEXT)

    def test_near_duplicate_sentence_is_dropped(self, relevance):
        ann = annotate(CONTEXT, relevance, threshold=0.8)
        by_text = {a["text"]: a for a in ann}
        paraphrase = by_text["The Eiffel Tower is located in Paris."]
        assert paraphrase["keep"] is False

    def test_duplicate_of_points_to_the_earlier_survivor(self, relevance):
        ann = annotate(CONTEXT, relevance, threshold=0.8)
        original_idx = [a["text"] for a in ann].index(
            "The Eiffel Tower is located in Paris, France."
        )
        dup = next(a for a in ann if a["text"] == "The Eiffel Tower is located in Paris.")
        assert dup["duplicate_of"] == original_idx

    def test_first_occurrence_always_survives(self, relevance):
        """The earliest sentence in a duplicate cluster is never the one
        dropped — later, later-scored sentences yield to it, not vice versa."""
        ann = annotate(CONTEXT, relevance, threshold=0.8)
        first = next(a for a in ann if a["text"] == "The Eiffel Tower is located in Paris, France.")
        assert first["keep"] is True
        assert first["duplicate_of"] is None

    def test_distinct_sentences_all_survive(self, relevance):
        ann = annotate(CONTEXT, relevance, threshold=0.8)
        by_text = {a["text"]: a for a in ann}
        assert by_text["It is named after the engineer Gustave Eiffel."]["keep"] is True
        assert by_text["It was the tallest man-made structure in the world for 41 years."]["keep"] is True

    def test_lower_threshold_catches_more_duplicates(self, relevance):
        """A looser threshold treats a weaker paraphrase as a duplicate too —
        'completed' vs 'finished' isn't similar enough to drop at 0.8, but is
        at 0.6."""
        strict = annotate(CONTEXT, relevance, threshold=0.8)
        loose = annotate(CONTEXT, relevance, threshold=0.6)
        strict_kept = sum(1 for a in strict if a["keep"])
        loose_kept = sum(1 for a in loose if a["keep"])
        assert loose_kept < strict_kept

    def test_short_context_is_left_alone(self, relevance):
        ann = annotate("Only one sentence here.", relevance, threshold=0.8)
        assert len(ann) == 1 and ann[0]["keep"]

    def test_each_entry_has_the_expected_keys(self, relevance):
        ann = annotate(CONTEXT, relevance, threshold=0.8)
        for a in ann:
            assert set(a.keys()) == {"text", "keep", "score", "duplicate_of"}
            assert isinstance(a["keep"], bool)

    def test_no_duplicates_keeps_everything(self, relevance):
        text = "Paris is in France. Tokyo is in Japan. Cairo is in Egypt."
        ann = annotate(text, relevance, threshold=0.8)
        assert all(a["keep"] for a in ann)


class TestMakeDeduper:
    def test_dedup_reduces_length_when_duplicates_exist(self, relevance):
        dedupe = make_deduper(relevance, threshold=0.8)
        assert len(dedupe("", CONTEXT)) < len(CONTEXT)

    def test_dropped_sentence_is_actually_absent(self, relevance):
        dedupe = make_deduper(relevance, threshold=0.8)
        result = dedupe("", CONTEXT)
        assert result.count("The Eiffel Tower is located in Paris") == 1

    def test_rejects_invalid_threshold(self, relevance):
        with pytest.raises(ValueError):
            make_deduper(relevance, threshold=0.0)
        with pytest.raises(ValueError):
            make_deduper(relevance, threshold=1.5)

    def test_output_preserves_reading_order(self, relevance):
        dedupe = make_deduper(relevance, threshold=0.8)
        kept = dedupe("", CONTEXT)
        positions = [CONTEXT.index(s) for s in split_sentences(kept)]
        assert positions == sorted(positions)

    def test_ignores_the_question_argument(self, relevance):
        """Deduplication looks only at the context — unlike trim, it should
        give the same output no matter what question is passed."""
        dedupe = make_deduper(relevance, threshold=0.8)
        assert dedupe("What year did it open?", CONTEXT) == dedupe("", CONTEXT)

    def test_text_with_no_near_duplicates_is_unchanged(self, relevance):
        text = "Paris is in France. Tokyo is in Japan. Cairo is in Egypt."
        dedupe = make_deduper(relevance, threshold=0.8)
        assert dedupe("", text) == text


class TestCliServerParity:
    """The web server would call annotate(); the CLI calls make_deduper().
    If these ever diverge, the demo would lie about what the engine does."""

    @pytest.mark.parametrize("threshold", [0.9, 0.8, 0.6, 0.4])
    def test_annotate_and_make_deduper_agree(self, relevance, threshold):
        via_cli = make_deduper(relevance, threshold=threshold)("", CONTEXT)
        ann = annotate(CONTEXT, relevance, threshold)
        via_server = " ".join(a["text"] for a in ann if a["keep"])
        assert via_cli == via_server
