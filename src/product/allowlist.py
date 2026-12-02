"""Hash and digital-signature allowlist (never by process/file name)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class HashAllowlist:
    """Reviewable, undoable allowlist keyed strictly by SHA-256 hash or signature."""

    def __init__(self, store_path: Path) -> None:
        self.store_path = store_path
        self.entries: dict[str, dict[str, Any]] = {}
        if store_path.exists():
            self.entries = dict(json.loads(store_path.read_text(encoding="utf-8")))

    def save(self) -> None:
        """Persist allowlist entries to JSON."""
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(json.dumps(self.entries, indent=2), encoding="utf-8")

    def allow(self, sha256: str, signer: str | None = None, note: str = "") -> None:
        """Add or update an allowlist entry by SHA-256 hash."""
        self.entries[sha256.lower()] = {
            "sha256": sha256.lower(),
            "signer": signer or "unsigned",
            "note": note,
        }
        self.save()

    def remove(self, sha256: str) -> bool:
        """Undo/remove an allowlist entry by SHA-256 hash."""
        removed = self.entries.pop(sha256.lower(), None) is not None
        if removed:
            self.save()
        return removed

    def is_allowed(self, sha256: str) -> bool:
        """Return True if the exact SHA-256 hash is allowlisted."""
        return sha256.lower() in self.entries
