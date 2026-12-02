"""Stage 4 deterministic splitting unit tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.splits.splitter import (
    generate_splits,
    load_splits_json,
    save_splits_json,
)

RATIOS = {"train": 0.60, "val": 0.20, "test": 0.20}


def _make_metadata() -> pd.DataFrame:
    rows = []
    # 5 ransomware families, 2 samples each
    for fam_idx in range(5):
        for s_idx in range(2):
            rows.append(
                {
                    "sample_id": f"r_{fam_idx}_{s_idx}",
                    "family": f"fam_{fam_idx}",
                    "label": 1,
                    "first_seen_date": f"2026-01-{10 + fam_idx * 2 + s_idx:02d}",
                }
            )
    # 10 benign samples
    for b_idx in range(10):
        rows.append(
            {
                "sample_id": f"b_{b_idx}",
                "family": "office",
                "label": 0,
                "first_seen_date": f"2026-01-{10 + b_idx:02d}",
            }
        )
    return pd.DataFrame(rows)


def test_random_split_disjoint_and_deterministic(tmp_path: Path) -> None:
    """Random split has zero sample overlap and is deterministic across seeds."""
    df = _make_metadata()
    s1 = generate_splits(df, "random", RATIOS, seed=42)
    s2 = generate_splits(df, "random", RATIOS, seed=42)
    assert s1 == s2

    tr, va, te = set(s1["train"]), set(s1["val"]), set(s1["test"])
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
    assert len(tr | va | te) == len(df)

    out_path = tmp_path / "splits.json"
    save_splits_json(s1, out_path)
    assert load_splits_json(out_path) == s1


def test_family_disjoint_split_has_no_family_leakage() -> None:
    """Family-disjoint split never shares a ransomware family across train/val/test."""
    df = _make_metadata()
    splits = generate_splits(df, "family_disjoint", RATIOS, seed=42)

    ransom_df = df[df["label"] == 1].set_index("sample_id")
    tr_fams = set(ransom_df.loc[ransom_df.index.isin(splits["train"]), "family"])
    va_fams = set(ransom_df.loc[ransom_df.index.isin(splits["val"]), "family"])
    te_fams = set(ransom_df.loc[ransom_df.index.isin(splits["test"]), "family"])

    assert tr_fams.isdisjoint(va_fams)
    assert tr_fams.isdisjoint(te_fams)
    assert va_fams.isdisjoint(te_fams)


def test_chronological_split_preserves_time_order() -> None:
    """Chronological split orders train <= val <= test by first_seen_date."""
    df = _make_metadata()
    splits = generate_splits(df, "chronological", RATIOS, seed=42)

    indexed = df.set_index("sample_id")
    max_train = indexed.loc[splits["train"], "first_seen_date"].max()
    min_val = indexed.loc[splits["val"], "first_seen_date"].min()
    max_val = indexed.loc[splits["val"], "first_seen_date"].max()
    min_test = indexed.loc[splits["test"], "first_seen_date"].min()

    assert max_train <= min_val
    assert max_val <= min_test
