"""Tests for the RNN agent, on small random data (no real windows needed)."""
import json

import numpy as np
import pytest

from src.agents.messages import AgentMessage
from src.agents.rnn_agent import RNNAgent, best_threshold, build_model

N_FEATURES = 5


def fake_windows(n=64):
    """Random windows of shape (n, 10, N_FEATURES) with a learnable label."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 10, N_FEATURES)).astype("float32")
    y = (X[:, :, 0].mean(axis=1) > 0).astype("float32")
    return X, y


@pytest.mark.parametrize("cell", ["simple", "lstm", "gru"])
def test_model_input_and_output_shapes(cell):
    X, _ = fake_windows(8)
    model = build_model(N_FEATURES, cell=cell)
    assert model.output_shape == (None, 1)
    scores = model.predict(X, verbose=0)
    assert scores.shape == (8, 1)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_best_threshold_separates_two_classes():
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    threshold, f1 = best_threshold(y, scores)
    assert 0.3 < threshold <= 0.8
    assert f1 == 1.0


def test_agent_returns_an_agent_message(tmp_path):
    X, y = fake_windows()
    model = build_model(N_FEATURES)
    model.fit(X, y, epochs=1, batch_size=16, verbose=0)
    model.save(tmp_path / "rnn.keras")
    (tmp_path / "rnn_meta.json").write_text(json.dumps({"threshold": 0.5}))

    agent = RNNAgent(tmp_path / "rnn.keras", tmp_path / "rnn_meta.json")
    message = agent.run(X[0], "w000001")
    assert isinstance(message, AgentMessage)
    assert message.agent == "rnn"
    assert message.window_id == "w000001"
    assert 0.0 <= message.score <= 1.0
    assert message.label in (0, 1)
    assert message.details == {"threshold": 0.5}


def test_agent_gives_a_clear_error_if_model_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="05_train_rnn"):
        RNNAgent(tmp_path / "missing.keras", tmp_path / "missing.json")
