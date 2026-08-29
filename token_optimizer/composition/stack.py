"""Phase 5 — compose optimizers into one stack.

The promise from Phase 1 was that optimizers compose without touching the
harness. Here it pays off. A full stack is just nesting the wrappers:

    cache  ->  (priced) model         # outermost: a cache hit skips everything
    trim   ->  context_transform      # shrinks the prompt on cache misses

Order matters and is deliberate:
  - Cache is OUTERMOST. A hit returns instantly for 0 tokens / 0 cost and never
    reaches the model, so it short-circuits the trim+model cost entirely.
  - Trim runs on the context before the prompt is built, so on a cache MISS the
    model sees the smaller, trimmed prompt — the savings compound: misses pay
    the trimmed price, hits pay nothing.

`make_model` is a *factory* (called fresh per stack) so each configuration gets
its own clean cache and model state.
"""

from typing import Callable, Tuple

from optimizers.call.cache import CachingClient
from harness.pipeline import Pipeline, identity_transform
from optimizers.call.routing import PricedClient
from optimizers.context.trim import make_trimmer


def _label(use_cache: bool, use_trim: bool) -> str:
    parts = [name for name, on in (("cache", use_cache), ("trim", use_trim)) if on]
    return "+".join(parts) if parts else "baseline"


def build_stack(
    make_model: Callable[[], object],
    relevance,
    use_cache: bool = False,
    cache_threshold: float = 0.95,
    use_trim: bool = False,
    keep_ratio: float = 0.5,
    price_in: float = 0.0,
    price_out: float = 0.0,
) -> Tuple[Pipeline, str]:
    """Compose the requested optimizers into a Pipeline. Returns (pipeline, label)."""
    model = make_model()

    # Attach pricing first so both cache-miss costs and cache-hit zeros are right.
    if price_in > 0 or price_out > 0:
        model = PricedClient(model, price_in, price_out)

    client = CachingClient(model, relevance, threshold=cache_threshold) if use_cache else model
    transform = make_trimmer(relevance, keep_ratio=keep_ratio) if use_trim else identity_transform

    return Pipeline(client, context_transform=transform), _label(use_cache, use_trim)