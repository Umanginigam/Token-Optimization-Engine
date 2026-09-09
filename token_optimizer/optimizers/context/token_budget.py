"""Token-budget-aware context selection.

Selects the highest-value combination of sentences that fits within a
target token budget, then restores their original reading order.
"""

from typing import List, Tuple

from harness.tokens import count_tokens


def select_by_token_budget(
    sentences: List[str],
    scores: List[float],
    token_budget: int,
) -> Tuple[List[str], int]:
    """Select the highest-value sentence combination within token_budget.

    Uses 0/1 knapsack dynamic programming to maximize total relevance score
    while respecting the token budget.

    Returns:
        selected_sentences: chosen sentences in original order
        used_tokens: total tokens in the selected context
    """
    if len(sentences) != len(scores):
        raise ValueError("sentences and scores must have the same length")

    if token_budget <= 0 or not sentences:
        return [], 0

    token_costs = [count_tokens(sentence) for sentence in sentences]

    # dp[b] = best total relevance score achievable with <= b tokens.
    dp = [0.0] * (token_budget + 1)

    # Keep track of which sentence indices form each solution.
    choices = [[] for _ in range(token_budget + 1)]

    for i, (cost, score) in enumerate(zip(token_costs, scores)):
        if cost > token_budget:
            continue

        # Traverse backwards so each sentence can be selected at most once.
        for budget in range(token_budget, cost - 1, -1):
            candidate_score = dp[budget - cost] + score

            if candidate_score > dp[budget]:
                dp[budget] = candidate_score
                choices[budget] = choices[budget - cost] + [i]

    selected = choices[token_budget]
    selected.sort()

    used_tokens = sum(token_costs[i] for i in selected)

    return [sentences[i] for i in selected], used_tokens