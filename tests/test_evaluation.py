"""Tests of the evaluation helpers (small hand-checked examples)."""
import pandas as pd
import pytest

from src.evaluation import (binary_metrics, macro_metrics, per_category_recall,
                            summary_table)


def test_binary_metrics_known_case():
    result = binary_metrics([0, 0, 1, 1, 1], [0, 1, 1, 1, 0])
    assert result["confusion_matrix"] == [[1, 1], [1, 2]]
    assert result["accuracy"] == pytest.approx(0.6)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["false_alarm_rate"] == pytest.approx(0.5)
    assert (result["n"], result["n_attacks"]) == (5, 3)


def test_binary_metrics_rejects_bad_input():
    with pytest.raises(ValueError):
        binary_metrics([0, 1], [0])
    with pytest.raises(ValueError):
        binary_metrics([], [])


def test_binary_metrics_without_predicted_attacks():
    result = binary_metrics([0, 0, 1, 1], [0, 0, 0, 0])
    assert result["confusion_matrix"] == [[2, 0], [2, 0]]
    assert result["precision"] == 0.0 and result["recall"] == 0.0 and result["f1"] == 0.0
    assert result["false_alarm_rate"] == 0.0


def test_per_category_recall_and_action_rate():
    cats = ["Normal", "DoS", "DoS", "Exploits", "Fuzzers"]
    actions = ["ALLOW", "BLOCK_IP", "ALLOW", "ISOLATE_HOST", "ISOLATE_HOST"]
    table = per_category_recall(cats, actions).set_index("attack_cat")
    assert "Normal" not in table.index
    assert table.loc["DoS", "n_windows"] == 2
    assert table.loc["DoS", "detected"] == 1
    assert table.loc["DoS", "recall"] == pytest.approx(0.5)
    assert table.loc["DoS", "correct_action_rate"] == pytest.approx(0.5)
    assert table.loc["Exploits", "recall"] == pytest.approx(1.0)
    assert table.loc["Exploits", "correct_action_rate"] == pytest.approx(1.0)
    assert table.loc["Fuzzers", "recall"] == pytest.approx(1.0)   # detected, wrong action
    assert table.loc["Fuzzers", "correct_action_rate"] == pytest.approx(0.0)
    assert table.loc["Worms", "n_windows"] == 0
    assert pd.isna(table.loc["Worms", "recall"])


def test_per_category_unknown_category():
    with pytest.raises(ValueError):
        per_category_recall(["Unknown"], ["ALLOW"])


def test_macro_metrics_known_case():
    true = ["ALLOW", "ALLOW", "ALERT", "BLOCK_IP"]
    pred = ["ALLOW", "ALERT", "ALERT", "ALLOW"]
    result = macro_metrics(true, pred)
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["precision"] == pytest.approx(1 / 3)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx((0.5 + 2 / 3 + 0) / 3)


def test_summary_table_text():
    text = summary_table({"RNN": {"level": "window", "accuracy": 0.9, "precision": 0.5,
                                  "recall": 2 / 3, "f1": 0.5714}})
    assert "RNN" in text and "window" in text and "0.6667" in text