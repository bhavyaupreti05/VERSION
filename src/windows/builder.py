"""Strict pre-te sliding-window sequence construction."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import TypeVar

import pandas as pd

T = TypeVar("T")


def slice_pre_te_events(
    events_df: pd.DataFrame,
    label: int,
    te_index: int | None,
    te_found: bool,
) -> pd.DataFrame:
    """Return events strictly before te_index for ransomware, or all events for benign.

    Rule 2: Any ransomware sample without te (te_found=False) is excluded (returns empty).
    """
    if label == 1:
        if not te_found or te_index is None or te_index <= 0:
            return events_df.iloc[0:0].copy()
        return events_df.iloc[:te_index].copy()
    return events_df.copy()


def build_sliding_windows(
    sequence: list[T],
    window_size: int,
    stride: int = 10,
) -> list[list[T]]:
    """Build sliding windows of length up to window_size from a sequence."""
    if not sequence or window_size <= 0 or stride <= 0:
        return []
    if len(sequence) <= window_size:
        return [list(sequence)]

    windows: list[list[T]] = []
    for start in range(0, len(sequence) - window_size + 1, stride):
        windows.append(list(sequence[start : start + window_size]))
    return windows


def match_length_distributions(
    benign_windows: list[list[T]],
    ransom_windows: list[list[T]],
    seed: int = 42,
) -> tuple[list[list[T]], list[list[T]]]:
    """Deterministically align benign and ransomware window length distributions (Rule 3)."""
    rng = random.Random(seed)
    benign_by_len: dict[int, list[list[T]]] = defaultdict(list)
    ransom_by_len: dict[int, list[list[T]]] = defaultdict(list)

    for w in benign_windows:
        benign_by_len[len(w)].append(w)
    for w in ransom_windows:
        ransom_by_len[len(w)].append(w)

    matched_benign: list[list[T]] = []
    matched_ransom: list[list[T]] = []

    for length in sorted(set(benign_by_len) & set(ransom_by_len)):
        b_list = list(benign_by_len[length])
        r_list = list(ransom_by_len[length])
        target_count = min(len(b_list), len(r_list))
        rng.shuffle(b_list)
        rng.shuffle(r_list)
        matched_benign.extend(b_list[:target_count])
        matched_ransom.extend(r_list[:target_count])

    return matched_benign, matched_ransom
