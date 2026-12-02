"""Train-only API-call vocabulary for sequence encoding."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable


class ApiVocabulary:
    """Maps API-call names to integer IDs, fitted strictly on training sequences."""

    def __init__(
        self,
        pad_token: str = "<PAD>",
        unk_token: str = "<UNK>",
        lowercase: bool = True,
        min_freq: int = 1,
    ) -> None:
        self.pad_token = pad_token
        self.unk_token = unk_token
        self.lowercase = lowercase
        self.min_freq = max(1, min_freq)
        self.token_to_id: dict[str, int] = {
            self.pad_token: 0,
            self.unk_token: 1,
        }

    def _normalize(self, token: str) -> str:
        return token.lower() if self.lowercase else token

    def fit(self, train_sequences: Iterable[Iterable[str]]) -> ApiVocabulary:
        """Fit vocabulary strictly on training sequences (Rule 1: No Leakage)."""
        counts: Counter[str] = Counter()
        for seq in train_sequences:
            for tok in seq:
                counts[self._normalize(str(tok))] += 1

        self.token_to_id = {
            self.pad_token: 0,
            self.unk_token: 1,
        }
        for tok, freq in sorted(counts.items()):
            if freq >= self.min_freq and tok not in self.token_to_id:
                self.token_to_id[tok] = len(self.token_to_id)
        return self

    def encode(self, sequence: Iterable[str]) -> list[int]:
        """Encode an API sequence to integer IDs, mapping unseen tokens to <UNK>."""
        unk_id = self.token_to_id[self.unk_token]
        return [self.token_to_id.get(self._normalize(str(tok)), unk_id) for tok in sequence]

    @property
    def size(self) -> int:
        """Return total vocabulary size including special tokens."""
        return len(self.token_to_id)

    def save(self, path: Path) -> None:
        """Persist vocabulary to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pad_token": self.pad_token,
            "unk_token": self.unk_token,
            "lowercase": self.lowercase,
            "min_freq": self.min_freq,
            "token_to_id": self.token_to_id,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ApiVocabulary:
        """Load a persisted vocabulary from JSON."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        vocab = cls(
            pad_token=payload["pad_token"],
            unk_token=payload["unk_token"],
            lowercase=bool(payload["lowercase"]),
            min_freq=int(payload["min_freq"]),
        )
        vocab.token_to_id = {str(k): int(v) for k, v in payload["token_to_id"].items()}
        return vocab
