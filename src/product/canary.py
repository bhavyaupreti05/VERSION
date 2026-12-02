"""Canary file manager for detecting unauthorized file tampering."""

from __future__ import annotations

import hashlib
from pathlib import Path


class CanaryMonitor:
    """Creates and verifies benign decoy canary files."""

    def __init__(self, canary_dir: Path, filenames: tuple[str, ...] = ("_canary_doc.txt", "_canary_sheet.csv")) -> None:
        self.canary_dir = canary_dir
        self.filenames = filenames
        self._baseline_hashes: dict[Path, str] = {}

    @staticmethod
    def _hash_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def deploy(self) -> list[Path]:
        """Create canary files and record their baseline SHA-256 hashes."""
        self.canary_dir.mkdir(parents=True, exist_ok=True)
        deployed: list[Path] = []
        for name in self.filenames:
            path = self.canary_dir / name
            content = f"RansomGuard canary decoy file: {name}\n".encode("utf-8")
            path.write_bytes(content)
            self._baseline_hashes[path] = self._hash_bytes(content)
            deployed.append(path)
        return deployed

    def check_integrity(self) -> list[str]:
        """Return list of tampered or missing canary file paths."""
        alerts: list[str] = []
        for path, expected_hash in self._baseline_hashes.items():
            if not path.exists():
                alerts.append(f"missing:{path.name}")
                continue
            current_hash = self._hash_bytes(path.read_bytes())
            if current_hash != expected_hash:
                alerts.append(f"modified:{path.name}")
        return alerts
