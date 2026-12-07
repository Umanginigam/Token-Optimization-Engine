from optimizers.context.token_budget import select_by_token_budget


def test_selects_highest_relevance_that_fits():
    sentences = [
        "The cat is sleeping.",
        "The capital of France is Paris.",
        "The dog is running.",
    ]

    scores = [0.1, 0.9, 0.2]

    # Large enough for one or two short sentences.
    selected, used = select_by_token_budget(
        sentences,
        scores,
        token_budget=8,
    )

    assert "The capital of France is Paris." in selected
    assert used <= 8


def test_returns_sentences_in_original_order():
    sentences = [
        "First sentence.",
        "Second important sentence.",
        "Third sentence.",
    ]

    scores = [0.1, 0.9, 0.8]

    selected, _ = select_by_token_budget(
        sentences,
        scores,
        token_budget=7,
    )

    assert selected == [
        "Second important sentence.",
        "Third sentence.",
    ]


def test_does_not_exceed_budget():
    sentences = [
        "This is a relatively long first sentence.",
        "This is another relatively long second sentence.",
        "This is a third relatively long sentence.",
    ]

    scores = [0.9, 0.8, 0.7]

    selected, used = select_by_token_budget(
        sentences,
        scores,
        token_budget=10,
    )

    assert used <= 10


def test_empty_input():
    selected, used = select_by_token_budget(
        [],
        [],
        token_budget=100,
    )

    assert selected == []
    assert used == 0


def test_mismatched_lengths():
    try:
        select_by_token_budget(
            ["one sentence"],
            [0.5, 0.3],
            token_budget=10,
        )
        assert False
    except ValueError:
        pass
def test_maximizes_relevance_within_budget():
    sentences = [
        "expensive",
        "medium",
        "another",
    ]

    scores = [0.95, 0.90, 0.85]

    selected, used = select_by_token_budget(
        sentences,
        scores,
        token_budget=2,
    )

    # "medium" + "another" fit within the budget and have
    # greater combined relevance than the single highest-scoring item.
    assert selected == [
        "medium",
        "another",
    ]
    assert used <= 2

# --- keep_ratio must mean what it says (second review, point 4) -----------

from harness.tokens import count_tokens  # noqa: E402
from optimizers.context.trim import (  # noqa: E402
    LexicalRelevance,
    make_token_budget_trimmer,
    split_sentences,
)

CONTEXT = (
    "Paris is the capital of France. "
    "The city has many museums and old bridges. "
    "Its river is called the Seine. "
    "Millions of tourists visit every single year. "
    "The metro system opened in nineteen hundred."
)
QUESTION = "What is the capital of France?"


def _kept_tokens(keep_ratio, min_sentences=1):
    trim = make_token_budget_trimmer(
        LexicalRelevance(), keep_ratio=keep_ratio, min_sentences=min_sentences
    )
    out = trim(QUESTION, CONTEXT)
    return out, sum(count_tokens(s) for s in split_sentences(out))


def test_zero_score_sentences_fill_leftover_budget():
    sentences = ["relevant one.", "filler a.", "filler b."]
    scores = [1.0, 0.0, 0.0]

    selected, used = select_by_token_budget(sentences, scores, token_budget=1000)

    assert selected == sentences
    assert used == sum(count_tokens(s) for s in sentences)


def test_keep_ratio_changes_how_much_is_kept():
    kept = [_kept_tokens(r)[1] for r in (1.0, 0.9, 0.7, 0.5, 0.3)]

    # More budget never keeps less, and the extremes really differ.
    assert kept == sorted(kept, reverse=True)
    assert kept[0] > kept[-1]
    assert len(set(kept)) >= 3


def test_full_ratio_returns_context_unchanged():
    out, _ = _kept_tokens(1.0)
    assert out == CONTEXT


def test_budget_is_hard_when_floor_already_met():
    total = sum(count_tokens(s) for s in split_sentences(CONTEXT))
    for ratio in (0.9, 0.7, 0.5, 0.3, 0.2):
        out, used = _kept_tokens(ratio)
        if len(split_sentences(out)) > 1:
            assert used <= int(total * ratio)


def test_respects_min_sentences():
    out, _ = _kept_tokens(0.05, min_sentences=3)
    assert len(split_sentences(out)) == 3


def test_keeps_most_relevant_sentence():
    out, _ = _kept_tokens(0.3)
    assert "Paris is the capital of France." in out
