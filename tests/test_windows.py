"""Stage 3 preprocessing and pre-te windowing unit tests (synthetic traces only)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

from src.preprocess.vocab import ApiVocabulary
from src.windows.builder import (
    build_sliding_windows,
    match_length_distributions,
    slice_pre_te_events,
)


def test_vocab_fit_on_train_only_maps_unseen_to_unk(tmp_path: Path) -> None:
    """Rule 1: Vocab fitted on train maps unseen val/test APIs to <UNK>."""
    train_seqs = [["CreateFileW", "ReadFile"], ["RegOpenKeyExW"]]
    vocab = ApiVocabulary(lowercase=True).fit(train_seqs)

    encoded_test = vocab.encode(["CreateFileW", "UnseenTestApi"])
    assert encoded_test[0] != vocab.token_to_id[vocab.unk_token]
    assert encoded_test[1] == vocab.token_to_id[vocab.unk_token]

    vocab_path = tmp_path / "vocab.json"
    vocab.save(vocab_path)
    loaded = ApiVocabulary.load(vocab_path)
    assert loaded.token_to_id == vocab.token_to_id


def test_pre_te_rule_excludes_events_at_or_after_te() -> None:
    """Rule 2: Ransomware windows use only events strictly before te_index."""
    te_index = 30
    events = pd.DataFrame(
        {
            "api_name": [
                f"pre_{i}" if i < te_index else f"post_{i}"
                for i in range(60)
            ]
        }
    )
    pre_df = slice_pre_te_events(events, label=1, te_index=te_index, te_found=True)
    assert len(pre_df) == te_index

    windows = build_sliding_windows(pre_df["api_name"].tolist(), window_size=25, stride=5)
    assert len(windows) > 0
    for win in windows:
        assert all(tok.startswith("pre_") for tok in win)
        assert not any(tok.startswith("post_") for tok in win)


def test_ransomware_without_te_is_excluded() -> None:
    """Rule 2: Ransomware samples with te_found=False produce zero pre-te events."""
    events = pd.DataFrame({"api_name": ["RegOpenKeyExW", "CreateFileW"]})
    pre_df = slice_pre_te_events(events, label=1, te_index=None, te_found=False)
    assert pre_df.empty


def test_window_sizes_and_matched_length_distributions() -> None:
    """Rule 3: Benign and ransomware windows have matching length distributions."""
    for w_size in (25, 50, 100, 200):
        seq = [f"api_{i}" for i in range(250)]
        wins = build_sliding_windows(seq, window_size=w_size, stride=10)
        assert all(len(w) == w_size for w in wins)

    benign_wins = [[1] * 25, [1] * 25, [1] * 25, [1] * 50]
    ransom_wins = [[2] * 25, [2] * 50, [2] * 50]

    matched_b, matched_r = match_length_distributions(benign_wins, ransom_wins, seed=42)
    assert Counter(len(w) for w in matched_b) == Counter(len(w) for w in matched_r)
    assert Counter(len(w) for w in matched_b) == {25: 1, 50: 1}
