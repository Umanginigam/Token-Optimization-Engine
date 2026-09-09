from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class OptimizationResult:
    original_tokens: int
    optimized_tokens: int
    optimized_content: Any

    @property
    def tokens_saved(self) -> int:
        return max(0, self.original_tokens - self.optimized_tokens)

    @property
    def savings_percent(self) -> float:
        if self.original_tokens == 0:
            return 0.0

        return (
            self.tokens_saved / self.original_tokens
        ) * 100


class Optimizer(ABC):

    @abstractmethod
    def optimize(self, *args, **kwargs) -> OptimizationResult:
        """Optimize input while preserving useful information."""
        raise NotImplementedError
