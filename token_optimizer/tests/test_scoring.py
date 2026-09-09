
from harness.scoring import (
    exact_match,
    f1_score,
    metric_max_over_ground_truths,
    normalize_answer,
)


class TestNormalizeAnswer:

    def test_lowercases(self):
        assert normalize_answer("Paris") == "paris"

    def test_removes_punctuation(self):
        assert normalize_answer("Paris!") == "paris"

    def test_removes_articles(self):
        assert normalize_answer("The Eiffel Tower") == "eiffel tower"

    def test_collapses_whitespace(self):
        assert normalize_answer("  Eiffel   Tower  ") == "eiffel tower"


class TestExactMatch:

    def test_identical_answers(self):
        assert exact_match("Paris", "Paris") == 1.0

    def test_case_and_punctuation_are_ignored(self):
        assert exact_match("Paris!", "paris") == 1.0

    def test_different_answers(self):
        assert exact_match("Paris", "London") == 0.0

    def test_empty_answers_match(self):
        assert exact_match("", "") == 1.0


class TestF1:

    def test_identical_answers_have_f1_one(self):
        assert f1_score("Paris", "Paris") == 1.0

    def test_no_overlap_has_f1_zero(self):
        assert f1_score("Paris", "London") == 0.0

    def test_partial_overlap(self):
        score = f1_score("Paris France", "Paris")
        assert 0.0 < score < 1.0

    def test_empty_answers(self):
        assert f1_score("", "") == 1.0
        assert f1_score("Paris", "") == 0.0
        assert f1_score("", "Paris") == 0.0


class TestMultipleGroundTruths:

    def test_takes_best_ground_truth(self):
        score = metric_max_over_ground_truths(
            f1_score,
            "Paris",
            ["London", "Paris", "Berlin"],
        )
        assert score == 1.0

    def test_empty_ground_truths(self):
        assert metric_max_over_ground_truths(
            f1_score,
            "Paris",
            [],
        ) == 0.0