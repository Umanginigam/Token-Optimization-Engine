"""Tests for optimizers/prompt/distill.py — the prompt distiller.

Three things matter here: HeuristicDistiller actually shrinks the prompt and
prefers rule-dense sentences over filler, LLMDistiller drives the client
correctly (and refuses to run on MockClient, which can't rephrase text), and
build_prompt_template produces something Pipeline can safely .format().
"""

import os

import pytest

from harness.tokens import count_tokens
from optimizers.prompt.distill import (
    ORIGINAL_INSTRUCTIONS,
    HeuristicDistiller,
    LLMDistiller,
    build_distiller_from_env,
    build_prompt_template,
)

INSTRUCTIONS = (
    "You are a helpful assistant. "
    "Never make up an answer that is not in the context. "
    "Always be polite. "
    "The weather today is nice. "
    "Do not repeat the question back to the user."
)


class FakeClient:
    """Stand-in for a real LLMClient — returns a fixed 'compressed' string
    so LLMDistiller can be tested without a network call."""

    name = "fake"

    def __init__(self, text="Never make up answers. Do not repeat the question."):
        self.text = text
        self.calls = []

    def generate(self, prompt, meta=None):
        self.calls.append({"prompt": prompt, "meta": meta})

        class _Result:
            def __init__(self, text):
                self.text = text

        return _Result(self.text)


class TestHeuristicDistiller:
    def test_reduces_token_count(self):
        distiller = HeuristicDistiller()
        distilled = distiller.distill(INSTRUCTIONS, target_tokens=15)
        assert count_tokens(distilled) < count_tokens(INSTRUCTIONS)

    def test_prefers_directive_sentences_over_filler(self):
        distiller = HeuristicDistiller()
        distilled = distiller.distill(INSTRUCTIONS, target_tokens=15)
        assert "weather" not in distilled.lower()
        assert "never make up" in distilled.lower()

    def test_never_returns_empty_for_nonempty_input(self):
        distiller = HeuristicDistiller()
        # A budget too small to fit even the top sentence still keeps one.
        assert distiller.distill(INSTRUCTIONS, target_tokens=1) != ""

    def test_generous_budget_keeps_everything(self):
        distiller = HeuristicDistiller()
        distilled = distiller.distill(INSTRUCTIONS, target_tokens=10_000)
        assert count_tokens(distilled) == count_tokens(INSTRUCTIONS)

    def test_output_is_a_subset_reassembled_in_original_order(self):
        distiller = HeuristicDistiller()
        distilled = distiller.distill(INSTRUCTIONS, target_tokens=15)
        positions = [INSTRUCTIONS.index(s) for s in distilled.split(". ") if s]
        assert positions == sorted(positions)

    def test_real_original_instructions_are_compressible(self):
        """The shipped example prompt should actually have room to shrink —
        otherwise the demo has nothing to show."""
        distiller = HeuristicDistiller()
        distilled = distiller.distill(ORIGINAL_INSTRUCTIONS, target_tokens=60)
        assert count_tokens(distilled) < count_tokens(ORIGINAL_INSTRUCTIONS)


class TestLLMDistiller:
    def test_calls_client_generate_and_returns_its_text(self):
        client = FakeClient(text="Compressed rules.")
        distiller = LLMDistiller(client)
        result = distiller.distill(INSTRUCTIONS, target_tokens=20)
        assert result == "Compressed rules."
        assert len(client.calls) == 1

    def test_prompt_asks_for_the_target_budget(self):
        client = FakeClient()
        LLMDistiller(client).distill(INSTRUCTIONS, target_tokens=42)
        assert "42" in client.calls[0]["prompt"]

    def test_falls_back_to_original_on_empty_response(self):
        client = FakeClient(text="   ")
        distiller = LLMDistiller(client)
        assert distiller.distill(INSTRUCTIONS, target_tokens=20) == INSTRUCTIONS


class TestBuildDistillerFromEnv:
    def test_defaults_to_heuristic(self, monkeypatch):
        monkeypatch.delenv("DISTILL", raising=False)
        assert isinstance(build_distiller_from_env(), HeuristicDistiller)

    def test_llm_requires_a_real_client(self, monkeypatch):
        monkeypatch.setenv("DISTILL", "llm")
        with pytest.raises(ValueError):
            build_distiller_from_env(client=None)

    def test_llm_refuses_mock_client(self, monkeypatch):
        monkeypatch.setenv("DISTILL", "llm")

        class Mock:
            name = "mock"

        with pytest.raises(ValueError):
            build_distiller_from_env(client=Mock())

    def test_llm_accepts_a_real_client(self, monkeypatch):
        monkeypatch.setenv("DISTILL", "llm")
        distiller = build_distiller_from_env(client=FakeClient())
        assert isinstance(distiller, LLMDistiller)

    def test_unknown_method_raises(self, monkeypatch):
        monkeypatch.setenv("DISTILL", "nonsense")
        with pytest.raises(ValueError):
            build_distiller_from_env()


class TestBuildPromptTemplate:
    def test_embeds_instructions(self):
        template = build_prompt_template("Be concise.")
        assert "Be concise." in template

    def test_has_context_and_question_placeholders(self):
        template = build_prompt_template("Be concise.")
        formatted = template.format(context="C", question="Q")
        assert "C" in formatted and "Q" in formatted

    def test_escapes_stray_braces_in_instructions(self):
        """An LLM-distilled block could contain a stray brace; it must not
        break the later .format(context=..., question=...) in Pipeline."""
        template = build_prompt_template("Use the {tone} you were given.")
        formatted = template.format(context="C", question="Q")
        assert "{tone}" in formatted

    def test_default_instructions_produce_a_valid_template(self):
        template = build_prompt_template(ORIGINAL_INSTRUCTIONS)
        # Must not raise — this is what run_prompt_distill.py relies on.
        template.format(context="some context", question="some question")
