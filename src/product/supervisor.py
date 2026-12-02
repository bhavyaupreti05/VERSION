"""Supervisor decision handler: suspend, plain-language evidence, Allow/Block logging."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class SupervisorPrompt:
    """Plain-language evidence presented to the user while process is suspended."""

    pid: int
    sha256: str
    is_signed: bool
    score: float
    evidence_summary: str
    requires_extra_confirmation: bool


class SupervisorHandler:
    """Handles suspend -> Allow/Block decisions with timeout-to-block default."""

    def __init__(self, decision_log_path: Path) -> None:
        self.decision_log_path = decision_log_path

    def build_prompt(
        self,
        pid: int,
        sha256: str,
        is_signed: bool,
        score: float,
        recent_apis: list[str],
    ) -> SupervisorPrompt:
        """Build a plain-language prompt for the suspended process."""
        extra_confirm = not is_signed
        summary = (
            f"Process {pid} exhibited suspicious pre-encryption activity "
            f"(P(ransomware)={score:.2f}, recent APIs: {', '.join(recent_apis[-5:])})."
        )
        return SupervisorPrompt(
            pid=pid,
            sha256=sha256,
            is_signed=is_signed,
            score=score,
            evidence_summary=summary,
            requires_extra_confirmation=extra_confirm,
        )

    def decide(
        self,
        prompt: SupervisorPrompt,
        user_callback: Callable[[SupervisorPrompt], str | None] | None = None,
    ) -> str:
        """Request user decision; defaults to 'block' on timeout or None."""
        raw_choice = user_callback(prompt) if user_callback is not None else None
        decision = raw_choice.lower() if raw_choice in ("allow", "block") else "block"
        self._log_decision(prompt, decision)
        return decision

    def _log_decision(self, prompt: SupervisorPrompt, decision: str) -> None:
        self.decision_log_path.parent.mkdir(parents=True, exist_ok=True)
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pid": prompt.pid,
            "sha256": prompt.sha256,
            "is_signed": prompt.is_signed,
            "score": prompt.score,
            "decision": decision,
            "verified_for_retraining": False,
        }
        with self.decision_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
