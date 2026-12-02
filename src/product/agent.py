"""Live Windows telemetry agent interface connecting scorer, policy, and supervisor."""

from __future__ import annotations

from typing import Callable

from src.preprocess.vocab import ApiVocabulary
from src.product.allowlist import HashAllowlist
from src.product.supervisor import SupervisorHandler
from src.response.policy import ResponsePolicy


class LiveAgent:
    """Monitors per-process API events and coordinates early-warning decisions."""

    def __init__(
        self,
        vocab: ApiVocabulary,
        score_fn: Callable[[list[int]], float],
        policy: ResponsePolicy,
        allowlist: HashAllowlist,
        supervisor: SupervisorHandler,
        window_size: int = 50,
    ) -> None:
        self.vocab = vocab
        self.score_fn = score_fn
        self.policy = policy
        self.allowlist = allowlist
        self.supervisor = supervisor
        self.window_size = window_size
        self._buffers: dict[int, list[str]] = {}

    def process_event(
        self,
        pid: int,
        sha256: str,
        is_signed: bool,
        api_name: str,
        user_callback=None,
    ) -> str:
        """Ingest one live API event for a process and return the resulting action."""
        if self.allowlist.is_allowed(sha256):
            return "allowed_by_hash"

        buf = self._buffers.setdefault(pid, [])
        buf.append(api_name)
        if len(buf) > self.window_size:
            del buf[0]

        encoded = self.vocab.encode(buf)
        score = float(self.score_fn(encoded))
        action = self.policy.step(score)

        if action == "suspend_simulated":
            prompt = self.supervisor.build_prompt(
                pid=pid,
                sha256=sha256,
                is_signed=is_signed,
                score=score,
                recent_apis=buf,
            )
            decision = self.supervisor.decide(prompt, user_callback=user_callback)
            return f"suspended:{decision}"
        return action
