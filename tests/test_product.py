"""Stage 9 product layer unit tests."""

from __future__ import annotations

from pathlib import Path

from src.preprocess.vocab import ApiVocabulary
from src.product.agent import LiveAgent
from src.product.allowlist import HashAllowlist
from src.product.canary import CanaryMonitor
from src.product.supervisor import SupervisorHandler
from src.response.policy import ResponsePolicy


def test_hash_allowlist_add_check_and_undo(tmp_path: Path) -> None:
    """Allowlist keys by SHA-256 hash and supports undoable removal."""
    store = tmp_path / "allowlist.json"
    al = HashAllowlist(store)
    sample_hash = "a" * 64
    assert not al.is_allowed(sample_hash)

    al.allow(sample_hash, signer="Microsoft", note="office")
    assert al.is_allowed(sample_hash)
    assert HashAllowlist(store).is_allowed(sample_hash)

    assert al.remove(sample_hash) is True
    assert not al.is_allowed(sample_hash)


def test_canary_monitor_detects_tampering_and_deletion(tmp_path: Path) -> None:
    """CanaryMonitor detects both modified and deleted decoy files."""
    canary_dir = tmp_path / "canaries"
    monitor = CanaryMonitor(canary_dir)
    deployed = monitor.deploy()
    assert len(deployed) == 2
    assert monitor.check_integrity() == []

    deployed[0].write_text("encrypted!", encoding="utf-8")
    deployed[1].unlink()
    alerts = monitor.check_integrity()
    assert f"modified:{deployed[0].name}" in alerts
    assert f"missing:{deployed[1].name}" in alerts


def test_supervisor_defaults_to_block_and_logs_decisions(tmp_path: Path) -> None:
    """Supervisor defaults to block on timeout and logs Allow/Block decisions."""
    log_path = tmp_path / "decisions.jsonl"
    sup = SupervisorHandler(log_path)

    prompt = sup.build_prompt(
        pid=999,
        sha256="b" * 64,
        is_signed=False,
        score=0.92,
        recent_apis=["CryptEncrypt", "WriteFile"],
    )
    assert prompt.requires_extra_confirmation is True
    assert sup.decide(prompt, user_callback=None) == "block"
    assert sup.decide(prompt, user_callback=lambda _: "allow") == "allow"
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 2


def test_live_agent_respects_allowlist_and_triggers_supervisor(tmp_path: Path) -> None:
    """LiveAgent bypasses allowlisted hashes and invokes supervisor on k high windows."""
    al = HashAllowlist(tmp_path / "allowlist.json")
    sup = SupervisorHandler(tmp_path / "decisions.jsonl")
    vocab = ApiVocabulary().fit([["CryptEncrypt"]])
    policy = ResponsePolicy(low_max=0.4, medium_max=0.75, consecutive_high_k=2)

    agent = LiveAgent(
        vocab=vocab,
        score_fn=lambda _: 0.9,
        policy=policy,
        allowlist=al,
        supervisor=sup,
    )

    allowed_hash = "c" * 64
    al.allow(allowed_hash)
    assert agent.process_event(1, allowed_hash, True, "CryptEncrypt") == "allowed_by_hash"

    unknown_hash = "d" * 64
    assert agent.process_event(2, unknown_hash, False, "CryptEncrypt") == "alert"
    assert agent.process_event(2, unknown_hash, False, "CryptEncrypt") == "suspended:block"
