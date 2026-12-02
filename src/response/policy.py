"""Simulated response policy for research-core evaluation (Rule 7: log/flag only)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ResponsePolicy:
    """Decides log / alert / suspend_simulated from streaming P(ransomware) scores."""

    low_max: float = 0.40
    medium_max: float = 0.75
    consecutive_high_k: int = 3
    _high_streak: int = 0

    def reset(self) -> None:
        """Reset consecutive high-score streak."""
        self._high_streak = 0

    def step(self, score: float) -> str:
        """Evaluate one window score and return simulated action."""
        if score >= self.medium_max:
            self._high_streak += 1
            if self._high_streak >= self.consecutive_high_k:
                return "suspend_simulated"
            return "alert"

        self._high_streak = 0
        if score >= self.low_max:
            return "alert"
        return "log"
