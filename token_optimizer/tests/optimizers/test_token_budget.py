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