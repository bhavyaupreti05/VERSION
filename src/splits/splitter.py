"""Deterministic train/val/test splitting strategies saved as JSON."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pandas as pd


def _partition_list(items: list[str], ratios: dict[str, float]) -> tuple[list[str], list[str], list[str]]:
    """Partition a list into (train, val, test) according to ratios."""
    n = len(items)
    n_train = int(n * float(ratios.get("train", 0.70)))
    n_val = int(n * float(ratios.get("val", 0.15)))
    train = items[:n_train]
    val = items[n_train : n_train + n_val]
    test = items[n_train + n_val :]
    return train, val, test


def make_random_split(
    metadata_df: pd.DataFrame,
    ratios: dict[str, float],
    seed: int = 42,
) -> dict[str, list[str]]:
    """Create a seeded random sample-level split (weak baseline)."""
    rng = random.Random(seed)
    sample_ids = [str(sid) for sid in metadata_df["sample_id"].tolist()]
    rng.shuffle(sample_ids)
    train, val, test = _partition_list(sample_ids, ratios)
    return {"train": train, "val": val, "test": test}


def make_family_disjoint_split(
    metadata_df: pd.DataFrame,
    ratios: dict[str, float],
    seed: int = 42,
) -> dict[str, list[str]]:
    """Split so no ransomware family appears in more than one of train/val/test."""
    rng = random.Random(seed)

    ransom_df = metadata_df[metadata_df["label"] == 1]
    benign_df = metadata_df[metadata_df["label"] == 0]

    families = sorted(ransom_df["family"].astype(str).unique().tolist())
    rng.shuffle(families)
    tr_fams, va_fams, te_fams = _partition_list(families, ratios)

    tr_r = ransom_df[ransom_df["family"].astype(str).isin(tr_fams)]["sample_id"].astype(str).tolist()
    va_r = ransom_df[ransom_df["family"].astype(str).isin(va_fams)]["sample_id"].astype(str).tolist()
    te_r = ransom_df[ransom_df["family"].astype(str).isin(te_fams)]["sample_id"].astype(str).tolist()

    benign_ids = benign_df["sample_id"].astype(str).tolist()
    rng.shuffle(benign_ids)
    tr_b, va_b, te_b = _partition_list(benign_ids, ratios)

    return {
        "train": sorted(tr_r + tr_b),
        "val": sorted(va_r + va_b),
        "test": sorted(te_r + te_b),
    }


def make_chronological_split(
    metadata_df: pd.DataFrame,
    ratios: dict[str, float],
) -> dict[str, list[str]]:
    """Split samples chronologically by first_seen_date (oldest -> train, newest -> test)."""
    ordered = metadata_df.sort_values(["first_seen_date", "sample_id"], kind="mergesort")
    sample_ids = ordered["sample_id"].astype(str).tolist()
    train, val, test = _partition_list(sample_ids, ratios)
    return {"train": train, "val": val, "test": test}


def generate_splits(
    metadata_df: pd.DataFrame,
    strategy: str,
    ratios: dict[str, float],
    seed: int = 42,
) -> dict[str, Any]:
    """Dispatch split generation by strategy name."""
    if strategy == "random":
        splits = make_random_split(metadata_df, ratios, seed=seed)
    elif strategy == "family_disjoint":
        splits = make_family_disjoint_split(metadata_df, ratios, seed=seed)
    elif strategy == "chronological":
        splits = make_chronological_split(metadata_df, ratios)
    else:
        raise ValueError(f"Unsupported split strategy: {strategy}")

    return {
        "strategy": strategy,
        "seed": seed,
        **splits,
    }


def save_splits_json(splits: dict[str, Any], path: Path) -> None:
    """Save splits dictionary to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2), encoding="utf-8")


def load_splits_json(path: Path) -> dict[str, Any]:
    """Load splits dictionary from JSON."""
    return dict(json.loads(path.read_text(encoding="utf-8")))
