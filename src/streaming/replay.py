"""Streaming trace replay engine for early-warning simulation."""

from __future__ import annotations

from typing import Any, Callable

from src.preprocess.vocab import ApiVocabulary
from src.response.policy import ResponsePolicy
from src.windows.builder import build_sliding_windows


def replay_trace(
    api_sequence: list[str],
    vocab: ApiVocabulary,
    score_fn: Callable[[list[int]], float],
    policy: ResponsePolicy,
    window_size: int = 50,
    stride: int = 10,
) -> dict[str, Any]:
    """Stream a trace window-by-window, score each window, and apply ResponsePolicy."""
    policy.reset()
    windows = build_sliding_windows(api_sequence, window_size=window_size, stride=stride)

    first_alert_idx: int | None = None
    first_suspend_idx: int | None = None
    decisions: list[dict[str, Any]] = []

    for win_idx, win in enumerate(windows):
        encoded = vocab.encode(win)
        score = float(score_fn(encoded))
        action = policy.step(score)
        end_event_idx = min(len(api_sequence) - 1, win_idx * stride + len(win) - 1)

        if action in ("alert", "suspend_simulated") and first_alert_idx is None:
            first_alert_idx = end_event_idx
        if action == "suspend_simulated" and first_suspend_idx is None:
            first_suspend_idx = end_event_idx

        decisions.append(
            {
                "window_index": win_idx,
                "end_event_index": end_event_idx,
                "score": score,
                "action": action,
            }
        )

    return {
        "num_windows": len(windows),
        "first_alert_event_index": first_alert_idx,
        "first_suspend_event_index": first_suspend_idx,
        "decisions": decisions,
    }
