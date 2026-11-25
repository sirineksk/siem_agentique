"""Tests for the tree features computed from the agents (fake agents)."""
import numpy as np
import pandas as pd
import pytest

from src.agents.response_agent import FEATURE_NAMES, features_from_agents


class FakeFilter:
    """Fake filter agent: the flow score is the first feature of each flow."""

    def score_windows(self, X):
        return np.asarray(X)[:, :, 0]


class FakeRNN:
    """Fake RNN agent: the score is the second feature of the first flow."""

    def score(self, X):
        return np.asarray(X)[:, 0, 1]


class WrongShapeFilter:
    """Broken filter agent: returns (n,) instead of (n, 10)."""

    def score_windows(self, X):
        return np.asarray(X)[:, 0, 0]


class WrongShapeRNN:
    """Broken RNN agent: returns (n, 10) instead of (n,)."""

    def score(self, X):
        return np.asarray(X)[:, :, 1]


def make_inputs():
    """Four fake windows and their meta."""
    X = np.random.default_rng(0).random((4, 10, 3))
    meta = pd.DataFrame({
        "window_id": ["w0", "w1", "w2", "w3"], "srcip": "1.2.3.4",
        "attack_cat": ["Normal", "DoS", "Exploits", "Fuzzers"],
        "unique_dst_ips": [1, 2, 3, 4], "unique_dst_ports": [5, 6, 7, 8],
        "dstip_main": "5.6.7.8"})
    return X, meta


def test_columns_and_values():
    X, meta = make_inputs()
    table = features_from_agents(X, meta, FakeFilter(), FakeRNN())
    assert list(table.columns) == ["window_id", "srcip", "attack_cat", *FEATURE_NAMES]
    assert table["filter_mean"].to_numpy() == pytest.approx(X[:, :, 0].mean(axis=1))
    assert table["filter_max"].to_numpy() == pytest.approx(X[:, :, 0].max(axis=1))
    assert table["rnn_score"].to_numpy() == pytest.approx(X[:, 0, 1])
    assert table["unique_dst_ips"].tolist() == [1, 2, 3, 4]
    assert table["attack_cat"].tolist() == ["Normal", "DoS", "Exploits", "Fuzzers"]


def test_length_mismatch_is_rejected():
    X, meta = make_inputs()
    with pytest.raises(ValueError):
        features_from_agents(X[:3], meta, FakeFilter(), FakeRNN())


def test_wrong_filter_shape_is_rejected():
    X, meta = make_inputs()
    with pytest.raises(ValueError):
        features_from_agents(X, meta, WrongShapeFilter(), FakeRNN())


def test_wrong_rnn_shape_is_rejected():
    X, meta = make_inputs()
    with pytest.raises(ValueError):
        features_from_agents(X, meta, FakeFilter(), WrongShapeRNN())