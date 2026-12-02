"""Seeded, train-only training utilities for PyTorch sequence models."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_train_pos_weight(y_train: np.ndarray) -> float:
    """Compute positive class weight (neg / pos) strictly from TRAIN labels (Rule 1)."""
    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    if pos <= 0.0:
        return 1.0
    return max(1e-6, neg / pos)


def train_torch_classifier(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    grad_clip_norm: float = 1.0,
    patience: int = 5,
    use_pos_weight: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a PyTorch binary classifier with early stopping on validation loss."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    pos_weight_val = (
        compute_train_pos_weight(y_train.cpu().numpy()) if use_pos_weight else 1.0
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )

    train_loader = DataLoader(
        TensorDataset(x_train, y_train.float()),
        batch_size=batch_size,
        shuffle=True,
    )

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            if grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(bx)

        train_loss = train_loss_sum / max(1, len(x_train))

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val.to(device))
            val_loss = float(criterion(val_logits, y_val.float().to(device)).item())

        history.append({"epoch": float(epoch), "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {"best_val_loss": best_val_loss, "history": history}
