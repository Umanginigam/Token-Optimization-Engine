"""Conversation data model and synthetic multi-turn generator.

In production conversational AI, a "context" is not a document — it's a growing
conversation history. Every new turn resends the entire history, so tokens grow
linearly: turn 20 carries all 19 previous turns even though only the last
message is new. That accumulation is the real cost, and it's what the compressor
targets.

This module provides:
  - Turn / Conversation: the data model
  - build_prompt: assembles a conversation into the prompt string the API sees
  - generate_conversations: synthetic but realistic multi-turn conversations
    for benchmarking, with controllable turn counts and message lengths
  - token_profile: shows where the tokens go at each turn (the "growth curve")
"""

import random
import re
from typing import List, Optional

from .tokens import count_tokens


class Turn:
    __slots__ = ("role", "content")

    def __init__(self, role: str, content: str):
        self.role = role      # "system" | "user" | "assistant"
        self.content = content

    def tokens(self) -> int:
        return count_tokens(self.content)

    def to_dict(self):
        return {"role": self.role, "content": self.content}


class Conversation:
    """A multi-turn conversation with a system prompt."""

    def __init__(self, system: str = "", turns: Optional[List[Turn]] = None):
        self.system = system
        self.turns: List[Turn] = turns or []

    def add(self, role: str, content: str):
        self.turns.append(Turn(role, content))

    @property
    def user_turns(self) -> List[Turn]:
        return [t for t in self.turns if t.role == "user"]

    @property
    def total_tokens(self) -> int:
        return count_tokens(self.system) + sum(t.tokens() for t in self.turns)

    def slice_to(self, n: int) -> "Conversation":
        """Return a copy with only the first n turns (system included)."""
        return Conversation(self.system, list(self.turns[:n]))


def build_prompt(
    system: str,
    history: List[Turn],
    current_question: str,
) -> str:
    """Assemble the prompt string the API actually sees.

    This is what you're paying tokens for on every call:
      System prompt + all history turns + the new user message.
    """
    parts = []
    if system:
        parts.append(f"System: {system}")
    for t in history:
        label = "User" if t.role == "user" else "Assistant"
        parts.append(f"{label}: {t.content}")
    parts.append(f"User: {current_question}")
    return "\n\n".join(parts)


def token_profile(conv: Conversation) -> List[dict]:
    """Show the token cost at each turn — the growth curve.

    Returns [{turn, total_tokens, new_tokens, history_tokens, pct_history}].
    This is the chart that makes the problem visceral: by turn 15, >95% of
    tokens are history you've already paid for.
    """
    sys_tok = count_tokens(conv.system)
    profile = []
    cumulative = sys_tok
    for i, t in enumerate(conv.turns):
        t_tok = t.tokens()
        cumulative += t_tok
        hist = cumulative - t_tok
        profile.append({
            "turn": i + 1,
            "role": t.role,
            "total_tokens": cumulative,
            "new_tokens": t_tok,
            "history_tokens": hist,
            "pct_history": round(100.0 * hist / cumulative, 1) if cumulative else 0,
        })
    return profile


# ---------------------------------------------------------------------------
# Synthetic conversation generator
# ---------------------------------------------------------------------------

_SYSTEM_PROMPTS = [
    (
        "You are a helpful customer support agent for TechCorp. You help users "
        "with account issues, billing questions, and technical troubleshooting. "
        "Always be polite and thorough. If you don't know the answer, say so "
        "and offer to escalate. Follow company policy: refunds within 30 days, "
        "no sharing of internal documentation, always verify account ownership "
        "before making changes. Log all actions in the ticket system."
    ),
    (
        "You are an AI coding assistant. Help the user write, debug, and review "
        "code. Explain your reasoning step by step. Prefer simple solutions over "
        "clever ones. When you see a bug, explain what went wrong before showing "
        "the fix. Use the user's preferred language and framework when possible."
    ),
    (
        "You are a travel planning assistant. Help users plan trips by suggesting "
        "destinations, itineraries, hotels, and activities. Consider their budget, "
        "travel dates, and preferences. Provide practical tips about visas, "
        "weather, and local customs. Always mention if a recommendation is "
        "seasonal or has booking requirements."
    ),
]

_USER_MESSAGES = [
    # Short queries (like real chat)
    "Can you help me with my account?",
    "What's the status of my order?",
    "I can't log in, it says invalid password.",
    "How do I change my email address?",
    "Is there a way to get a refund?",
    "Can you explain how the billing works?",
    "I'm getting an error when I try to upload a file.",
    "What payment methods do you accept?",
    "My subscription renewed but I wanted to cancel.",
    "Can you check if my payment went through?",
    "I need to update my shipping address.",
    "Why was I charged twice?",
    "How long does shipping usually take?",
    "Can I upgrade my plan?",
    "The app crashed when I opened settings.",
    "Do you have a student discount?",
    "I forgot my security question answer.",
    "Can you transfer my data to a new account?",
    "What's the difference between the basic and pro plan?",
    "I received the wrong item in my order.",
]

_ASSISTANT_RESPONSES = [
    # Medium-length, realistic responses
    (
        "I'd be happy to help you with that. Let me pull up your account details. "
        "Could you please provide me with the email address associated with your "
        "account? I'll also need to verify your identity with the last four digits "
        "of the payment method on file."
    ),
    (
        "I can see your order in our system. It was shipped yesterday via standard "
        "delivery and should arrive within 3-5 business days. I'll send you the "
        "tracking number by email. Would you like me to do anything else?"
    ),
    (
        "I'm sorry you're having trouble logging in. This usually happens when the "
        "password has expired or there have been too many failed attempts. Let me "
        "check your account status. In the meantime, you can try resetting your "
        "password through the 'Forgot Password' link on the login page."
    ),
    (
        "To change your email address, go to Settings, then Account, then click "
        "on your email. You'll need to verify the new email address by clicking "
        "the link we send. The change takes effect immediately. Note that this "
        "will also change your login credentials."
    ),
    (
        "Our refund policy allows returns within 30 days of purchase. Since your "
        "order was placed 12 days ago, you're eligible. I can initiate the refund "
        "right now if you'd like. The amount will be credited back to your original "
        "payment method within 5-7 business days."
    ),
    (
        "Great question. Your billing cycle starts on the first of each month. "
        "We charge the monthly rate based on your plan tier. If you upgrade mid-"
        "month, you'll only be charged the prorated difference for the remaining "
        "days. You can view your full billing history under Settings > Billing."
    ),
    (
        "That error is usually caused by a file that exceeds our size limit. "
        "The maximum file size is 25MB for free accounts and 100MB for pro. "
        "Could you tell me the file size and format? Also, which browser and "
        "operating system are you using? That will help me narrow it down."
    ),
    (
        "We currently accept Visa, MasterCard, American Express, and PayPal. "
        "We also support Apple Pay and Google Pay for mobile transactions. "
        "For enterprise accounts, we offer invoiced billing with NET-30 terms. "
        "Would you like to update your payment method?"
    ),
]


def generate_conversations(
    n: int = 10,
    min_turns: int = 8,
    max_turns: int = 24,
    seed: int = 42,
) -> List[Conversation]:
    """Generate n synthetic but realistic multi-turn conversations.

    Each has a system prompt + alternating user/assistant turns.
    The lengths are realistic: user messages are short (chat-like),
    assistant responses are medium (explanation-like). Turn counts
    vary so the benchmark covers both shallow and deep conversations.
    """
    rng = random.Random(seed)
    convs = []

    for _ in range(n):
        system = rng.choice(_SYSTEM_PROMPTS)
        n_turns = rng.randint(min_turns, max_turns)
        conv = Conversation(system=system)

        for turn_i in range(n_turns):
            if turn_i % 2 == 0:
                conv.add("user", rng.choice(_USER_MESSAGES))
            else:
                conv.add("assistant", rng.choice(_ASSISTANT_RESPONSES))

        convs.append(conv)

    return convs