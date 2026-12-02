"""Stage 9 Product Layer: allowlist, canary monitor, supervisor, and live agent."""

from src.product.agent import LiveAgent
from src.product.allowlist import HashAllowlist, compute_sha256
from src.product.canary import CanaryMonitor
from src.product.supervisor import SupervisorHandler, SupervisorPrompt

__all__ = [
    "CanaryMonitor",
    "HashAllowlist",
    "LiveAgent",
    "SupervisorHandler",
    "SupervisorPrompt",
    "compute_sha256",
]
