"""Stages 6-8 unit tests: LSTM/GRU, evaluation metrics, streaming replay, response policy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.evaluate.metrics import (
    compute_early_warning_latency,
    compute_pr_auc,
    evaluate_benign_false_positives,
    evaluate_per_family,
)
from src.models.sequence import SequenceClassifier
from src.preprocess.vocab import ApiVocabulary
from src.response.policy import ResponsePolicy
from src.streaming.replay import replay_trace
from src.train.trainer import set_seed, train_torch_classifier


def test_sequence_classifier_lstm_and_gru() -> None:
    """Both LSTM and GRU variants forward-pass, train, and output probabilities in [0, 1]."""
    set_seed(42)
    x_train = torch.randint(1, 15, (12, 25))
    y_train = torch.tensor([0] * 6 + [1] * 6)
    x_val = torch.randint(1, 15, (6, 25))
    y_val = torch.tensor([0] * 3 + [1] * 3)

    for cell in ("lstm", "gru"):
        model = SequenceClassifier(
            vocab_size=20,
            embedding_dim=16,
            hidden_size=16,
            num_layers=1,
            cell_type=cell,
        )
        res = train_torch_classifier(
            model, x_train, y_train, x_val, y_val, epochs=2, batch_size=6, seed=42
        )
        assert len(res["history"]) >= 1
        probs = model.predict_proba(x_val)
        assert probs.shape == (6,)
        assert torch.all((probs >= 0.0) & (probs <= 1.0))


def test_evaluation_metrics_pr_auc_latency_family_benign_fp() -> None:
    """PR-AUC, latency, per-family, and per-benign-app metrics compute expected values."""
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.8, 0.9, 0.4])
    assert compute_pr_auc(y_true, y_score) > 0.5
    assert compute_early_warning_latency(te_index=100, alert_index=40) == 60
    assert compute_early_warning_latency(te_index=100, alert_index=None) is None

    meta = pd.DataFrame(
        [
            {"sample_id": "b1", "family": "office", "label": 0},
            {"sample_id": "b2", "family": "browser", "label": 0},
            {"sample_id": "r1", "family": "lockbit", "label": 1},
            {"sample_id": "r2", "family": "lockbit", "label": 1},
        ]
    )
    fam_res = evaluate_per_family(meta, y_score, threshold=0.5)
    assert fam_res["lockbit"]["count"] == 2
    assert fam_res["lockbit"]["detection_rate"] == 0.5

    fp_res = evaluate_benign_false_positives(meta, y_score, threshold=0.5)
    assert fp_res["office"]["false_positive_rate"] == 0.0
    assert fp_res["browser"]["false_positive_rate"] == 1.0


def test_response_policy_and_streaming_replay() -> None:
    """ResponsePolicy triggers suspend_simulated only after k consecutive high windows."""
    policy = ResponsePolicy(low_max=0.40, medium_max=0.75, consecutive_high_k=3)
    assert policy.step(0.2) == "log"
    assert policy.step(0.5) == "alert"
    assert policy.step(0.8) == "alert"
    assert policy.step(0.8) == "alert"
    assert policy.step(0.8) == "suspend_simulated"

    vocab = ApiVocabulary().fit([["CreateFileW", "CryptEncrypt", "WriteFile"]])
    seq = ["CreateFileW"] * 10 + ["CryptEncrypt"] * 40

    def fake_score(encoded: list[int]) -> float:
        crypt_id = vocab.token_to_id["cryptencrypt"]
        return 0.9 if crypt_id in encoded else 0.1

    replay = replay_trace(
        api_sequence=seq,
        vocab=vocab,
        score_fn=fake_score,
        policy=policy,
        window_size=25,
        stride=5,
    )
    assert replay["num_windows"] > 0
    assert replay["first_alert_event_index"] is not None
    assert replay["first_suspend_event_index"] is not None
