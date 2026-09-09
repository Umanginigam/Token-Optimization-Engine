from harness.conversation import Turn
from optimizers.context.history import Adaptive, TurnRelevance


def make_turns():
    return [
        Turn("user", "Tell me about Python"),
        Turn("assistant", "Python is a programming language."),
        Turn("user", "Tell me about databases"),
        Turn("assistant", "Databases store and retrieve structured data."),
        Turn("user", "Explain machine learning"),
        Turn("assistant", "Machine learning learns patterns from data."),
    ]


def assert_no_orphaned_pairs(original, compressed):
    original_roles = [(t.role, t.content) for t in original]
    compressed_roles = [(t.role, t.content) for t in compressed]

    for i, (role, content) in enumerate(original_roles):
        if role == "user" and i + 1 < len(original_roles):
            next_role, next_content = original_roles[i + 1]

            if next_role == "assistant":
                user_kept = (role, content) in compressed_roles
                assistant_kept = (next_role, next_content) in compressed_roles

                assert user_kept == assistant_kept


def test_turn_relevance_keeps_user_assistant_pairs_atomic():
    turns = make_turns()

    _, compressed = TurnRelevance(
        keep_ratio=0.5,
        min_turns=0,
    ).compress(
        "You are helpful.",
        turns,
        "Tell me about machine learning",
    )

    assert_no_orphaned_pairs(turns, compressed)


def test_adaptive_keeps_user_assistant_pairs_atomic():
    turns = make_turns()

    _, compressed = Adaptive(
        max_total_tokens=30,
        min_recent=2,
    ).compress(
        "You are helpful.",
        turns,
        "Tell me about machine learning",
    )

    assert_no_orphaned_pairs(turns, compressed)


def test_turn_relevance_preserves_original_order():
    turns = make_turns()

    _, compressed = TurnRelevance(
        keep_ratio=1.0,
        min_turns=0,
    ).compress(
        "You are helpful.",
        turns,
        "machine learning",
    )

    assert compressed == turns


def test_adaptive_preserves_original_order():
    turns = make_turns()

    _, compressed = Adaptive(
        max_total_tokens=1000,
        min_recent=2,
    ).compress(
        "You are helpful.",
        turns,
        "machine learning",
    )

    positions = [turns.index(turn) for turn in compressed]

    assert positions == sorted(positions)


def test_incomplete_history_does_not_crash():
    turns = [
        Turn("user", "Hello"),
        Turn("assistant", "Hi there"),
        Turn("user", "This message has no response yet"),
    ]

    _, compressed_relevance = TurnRelevance(
        keep_ratio=0.5,
        min_turns=0,
    ).compress(
        "You are helpful.",
        turns,
        "Hello",
    )

    _, compressed_adaptive = Adaptive(
        max_total_tokens=30,
        min_recent=2,
    ).compress(
        "You are helpful.",
        turns,
        "Hello",
    )

    assert compressed_relevance
    assert compressed_adaptive
