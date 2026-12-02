"""Pluggable, config-driven pre-encryption boundary (te) detection."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.ingest.schema import TeResult


class TeDetector:
    """Detects the first destructive file operation index (te) in an event sequence."""

    def __init__(self, te_config: dict[str, Any]) -> None:
        self.enable_primary_rule: bool = bool(te_config.get("enable_primary_rule", True))
        self.enable_fallback_rule: bool = bool(te_config.get("enable_fallback_rule", True))
        self.fallback_consecutive_writes: int = int(
            te_config.get("fallback_consecutive_writes", 5)
        )
        self.crypto_apis: set[str] = {
            api.lower() for api in te_config.get("crypto_apis", [])
        }
        self.destructive_file_apis: set[str] = {
            api.lower() for api in te_config.get("destructive_file_apis", [])
        }
        self.file_write_apis: set[str] = {
            api.lower() for api in te_config.get("file_write_apis", [])
        }
        self.user_doc_categories: set[str] = {
            cat.lower() for cat in te_config.get("user_doc_categories", ["user_document"])
        }

    def _detect_rule1(self, events: pd.DataFrame) -> int | None:
        """Rule 1: first write/rename/delete on a user-document file after crypto API activity."""
        seen_crypto = False
        for idx, row in enumerate(events.itertuples(index=False)):
            api = str(row.api_name).lower()
            file_cat = str(row.file_category).lower()
            if api in self.crypto_apis:
                seen_crypto = True
                continue
            if seen_crypto and api in self.destructive_file_apis and file_cat in self.user_doc_categories:
                return idx
        return None

    def _detect_rule2_fallback(self, events: pd.DataFrame) -> int | None:
        """Rule 2 (fallback): first N consecutive file writes."""
        n_required = max(1, self.fallback_consecutive_writes)
        consecutive = 0
        for idx, row in enumerate(events.itertuples(index=False)):
            api = str(row.api_name).lower()
            if api in self.file_write_apis:
                consecutive += 1
                if consecutive >= n_required:
                    return idx - n_required + 1
            else:
                consecutive = 0
        return None

    def detect(self, events: pd.DataFrame) -> TeResult:
        """Run configured te rules in priority order and return TeResult."""
        if events.empty:
            return TeResult(te_index=None, te_rule_fired="none", te_found=False)

        if self.enable_primary_rule:
            te_idx = self._detect_rule1(events)
            if te_idx is not None:
                return TeResult(
                    te_index=te_idx,
                    te_rule_fired="rule1_crypto_then_user_doc_destructive",
                    te_found=True,
                )

        if self.enable_fallback_rule:
            te_idx = self._detect_rule2_fallback(events)
            if te_idx is not None:
                return TeResult(
                    te_index=te_idx,
                    te_rule_fired="rule2_fallback_consecutive_writes",
                    te_found=True,
                )

        return TeResult(te_index=None, te_rule_fired="none", te_found=False)
