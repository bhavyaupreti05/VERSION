"""Normalized event and sample metadata schemas for ingestion."""

from __future__ import annotations

from dataclasses import dataclass

EVENT_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "family",
    "label",
    "timestamp",
    "pid",
    "api_name",
    "return_value",
    "file_category",
    "source_dataset",
)

METADATA_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "family",
    "label",
    "first_seen_date",
    "source_dataset",
    "te_index",
    "te_rule_fired",
    "te_found",
)


@dataclass(frozen=True)
class TeResult:
    """Result of pre-encryption boundary (te) detection for one sample."""

    te_index: int | None
    te_rule_fired: str
    te_found: bool
