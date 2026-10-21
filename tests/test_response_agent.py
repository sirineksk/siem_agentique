"""Tests for the response agent (fake data only, no trained model needed)."""
import joblib
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from config import ACTIONS, ATTACK_ACTION_MAP
from src.agents.messages import ResponseDecision
from src.agents.response_agent import (FEATURE_NAMES, ResponseAgent,
                                       action_label, build_tree,
                                       evaluate_tree, make_feature_table,
                                       make_labels, rare_actions, train_tree,
                                       window_features)

# Fake feature values (filter_mean, filter_max, rnn_score, ips, ports) per action
CENTERS = {
    "ALLOW": [0.05, 0.10, 0.05, 1, 1],
    "ALERT": [0.30, 0.50, 0.35, 3, 10],
    "BLOCK_IP": [0.60, 0.80, 0.65, 2, 3],
    "ISOLATE_HOST": [0.90, 0.97, 0.93, 5, 8],
}


def make_fake_tree():
    """Train a small tree on fake, perfectly separated data."""
    rows, labels = [], []
    for action, values in CENTERS.items():
        rows += [values] * 10
        labels += [action] * 10
    return build_tree().fit(pd.DataFrame(rows, columns=FEATURE_NAMES), labels)


def as_features(values):
    """Turn a list of five values into a feature dictionary."""
    return dict(zip(FEATURE_NAMES, values))


@pytest.fixture
def agent():
    return ResponseAgent(make_fake_tree())


@pytest.mark.parametrize("action", list(CENTERS))
def test_predicts_each_action(agent, action):
    decision = agent.run(as_features(CENTERS[action]), "w000001", "1.2.3.4", "10.0.0.5")
    assert decision.action == action
    assert decision.action in ACTIONS


def test_decision_fields(agent):
    feats = as_features(CENTERS["ISOLATE_HOST"])
    decision = agent.run(feats, "w000042", "175.45.176.2", "149.171.126.10")
    assert isinstance(decision, ResponseDecision)
    assert decision.window_id == "w000042"
    assert decision.srcip == "175.45.176.2"
    assert decision.target_host == "149.171.126.10"
    assert decision.features == feats
    assert "ISOLATE_HOST" in decision.reason


def test_missing_feature_is_rejected(agent):
    feats = as_features(CENTERS["ALLOW"])
    del feats["rnn_score"]
    with pytest.raises(ValueError):
        agent.run(feats, "w1", "1.2.3.4", "10.0.0.5")


def test_non_finite_value_is_rejected(agent):
    feats = as_features(CENTERS["ALLOW"])
    feats["filter_max"] = float("nan")
    with pytest.raises(ValueError):
        agent.run(feats, "w1", "1.2.3.4", "10.0.0.5")


def test_action_label_matches_config():
    for category, action in ATTACK_ACTION_MAP.items():
        assert action_label(category) == action
        assert action in ACTIONS


def test_action_label_unknown_category():
    with pytest.raises(ValueError):
        action_label("Unknown")


def test_rejects_tree_with_unknown_actions():
    X = pd.DataFrame([CENTERS["ALLOW"], CENTERS["ALERT"]], columns=FEATURE_NAMES)
    bad_tree = DecisionTreeClassifier().fit(X, ["FOO", "BAR"])
    with pytest.raises(ValueError):
        ResponseAgent(bad_tree)


def test_load_roundtrip(tmp_path):
    path = tmp_path / "tree.joblib"
    joblib.dump(make_fake_tree(), path)
    loaded = ResponseAgent.load(path)
    decision = loaded.run(as_features(CENTERS["BLOCK_IP"]), "w1", "1.2.3.4", "10.0.0.5")
    assert decision.action == "BLOCK_IP"


def fake_windows(per_class):
    """Fake windows meta and scores: one attack category per action."""
    categories = {"ALLOW": "Normal", "ALERT": "Fuzzers",
                  "BLOCK_IP": "DoS", "ISOLATE_HOST": "Exploits"}
    rows = []
    for action, category in categories.items():
        rows += [(category, *CENTERS[action])] * per_class
    df = pd.DataFrame(rows, columns=["attack_cat", *FEATURE_NAMES])
    meta = df[["attack_cat", "unique_dst_ips", "unique_dst_ports"]]
    return meta, df["filter_mean"], df["filter_max"], df["rnn_score"]


def test_window_features_names():
    feats = window_features(0.1, 0.2, 0.3, 4, 5)
    assert list(feats) == FEATURE_NAMES
    assert feats["rnn_score"] == 0.3


def test_feature_table_and_labels():
    meta, mean, maximum, rnn = fake_windows(per_class=2)
    table = make_feature_table(mean, maximum, rnn, meta)
    assert list(table.columns) == FEATURE_NAMES
    assert len(table) == 8
    assert table.iloc[0].tolist() == CENTERS["ALLOW"]
    assert make_labels(meta) == (["ALLOW"] * 2 + ["ALERT"] * 2
                                 + ["BLOCK_IP"] * 2 + ["ISOLATE_HOST"] * 2)


def test_feature_table_rejects_bad_input():
    meta, mean, maximum, rnn = fake_windows(per_class=2)
    with pytest.raises(ValueError):
        make_feature_table(mean.iloc[:-1], maximum, rnn, meta)  # different length
    bad = maximum.copy()
    bad.iloc[0] = float("nan")
    with pytest.raises(ValueError):
        make_feature_table(mean, bad, rnn, meta)


def test_rare_actions():
    labels = ["ALLOW"] * 25 + ["ALERT"] * 19 + ["BLOCK_IP"] * 20
    assert rare_actions(labels) == ["ALERT", "ISOLATE_HOST"]


def test_train_and_evaluate_on_separated_data():
    meta, mean, maximum, rnn = fake_windows(per_class=25)
    features = make_feature_table(mean, maximum, rnn, meta)
    labels = make_labels(meta)
    result = evaluate_tree(train_tree(features, labels), features, labels)
    assert result["accuracy"] == pytest.approx(1.0)
    assert result["macro_f1"] == pytest.approx(1.0)
    assert result["labels"] == ACTIONS
    assert result["confusion_matrix"] == [[25, 0, 0, 0], [0, 25, 0, 0],
                                          [0, 0, 25, 0], [0, 0, 0, 25]]
    assert result["support"] == dict.fromkeys(ACTIONS, 25)


def test_evaluate_with_a_missing_class():
    meta, mean, maximum, rnn = fake_windows(per_class=5)
    features = make_feature_table(mean, maximum, rnn, meta)
    labels = make_labels(meta)
    tree = train_tree(features, labels)
    keep = [i for i, label in enumerate(labels) if label != "ISOLATE_HOST"]
    result = evaluate_tree(tree, features.iloc[keep], [labels[i] for i in keep])
    assert result["macro_f1"] == pytest.approx(1.0)
    assert result["confusion_matrix"][3] == [0, 0, 0, 0]
    assert result["support"]["ISOLATE_HOST"] == 0