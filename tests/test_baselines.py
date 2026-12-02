"""Stage 5 baseline model unit tests (synthetic sequences only)."""

from __future__ import annotations

import numpy as np
import torch

from src.models.baselines import CNN1DClassifier, TabularBaseline
from src.train.trainer import compute_train_pos_weight, set_seed, train_torch_classifier


def test_tabular_baselines_fit_and_predict_proba() -> None:
    """Logistic Regression and Random Forest fit on train only and output valid probabilities."""
    train_seqs = [
        ["CreateFileW", "ReadFile", "CloseHandle"],
        ["RegOpenKeyExW", "ReadFile", "CloseHandle"],
        ["CryptEncrypt", "WriteFile", "MoveFileW"],
        ["BCryptEncrypt", "WriteFile", "DeleteFileW"],
    ]
    y_train = np.array([0, 0, 1, 1])
    test_seqs = [["CreateFileW", "ReadFile"], ["CryptEncrypt", "WriteFile"]]

    for model_type in ("logistic_regression", "random_forest"):
        model = TabularBaseline(model_type=model_type, seed=42).fit(train_seqs, y_train)
        probs = model.predict_proba(test_seqs)
        assert probs.shape == (2,)
        assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_cnn1d_forward_and_train_loop() -> None:
    """1D-CNN forward pass and train_torch_classifier run cleanly on synthetic tensors."""
    set_seed(42)
    x_train = torch.randint(1, 20, (16, 25))
    y_train = torch.tensor([0] * 8 + [1] * 8)
    x_val = torch.randint(1, 20, (8, 25))
    y_val = torch.tensor([0] * 4 + [1] * 4)

    model = CNN1DClassifier(vocab_size=25, embedding_dim=16, num_filters=8, kernel_sizes=(3, 5))
    logits = model(x_train)
    assert logits.shape == (16,)

    result = train_torch_classifier(
        model,
        x_train,
        y_train,
        x_val,
        y_val,
        epochs=3,
        batch_size=8,
        seed=42,
    )
    assert "best_val_loss" in result
    assert len(result["history"]) >= 1


def test_compute_train_pos_weight() -> None:
    """Positive class weight equals neg / pos on train labels."""
    y = np.array([0, 0, 0, 1])
    assert compute_train_pos_weight(y) == 3.0
