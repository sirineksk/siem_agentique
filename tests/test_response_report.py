"""Tests for the response agent outputs (metrics, figures, training script)."""
import json
import subprocess
import sys

import pandas as pd

import config
from src.agents.response_agent import (FEATURE_NAMES, evaluate_tree,
                                       plot_confusion_png, plot_tree_png,
                                       save_metrics, train_tree)

SCRIPT = config.PROJECT_ROOT / "scripts" / "06_train_response.py"
PNG_SIGNATURE = b"\x89PNG"


def small_tree_and_result():
    """A tiny tree on fake data and its evaluation."""
    rows = [[0.1, 0.1, 0.1, 1, 1]] * 10 + [[0.9, 0.95, 0.9, 5, 8]] * 10
    features = pd.DataFrame(rows, columns=FEATURE_NAMES)
    labels = ["ALLOW"] * 10 + ["ISOLATE_HOST"] * 10
    tree = train_tree(features, labels)
    return tree, evaluate_tree(tree, features, labels)


def run_script(*args):
    """Run the training script in a separate process."""
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=config.PROJECT_ROOT,
                          capture_output=True, text=True, timeout=120)


def test_save_metrics_and_plots(tmp_path):
    tree, result = small_tree_and_result()
    save_metrics(result, tmp_path / "m.json")
    assert json.loads((tmp_path / "m.json").read_text())["accuracy"] == 1.0
    plot_tree_png(tree, tmp_path / "tree.png")
    plot_confusion_png(result, tmp_path / "confusion.png")
    for name in ("tree.png", "confusion.png"):
        assert (tmp_path / name).read_bytes().startswith(PNG_SIGNATURE)


def test_demo_script_creates_outputs(tmp_path):
    done = run_script("--demo", "--out", str(tmp_path))
    assert done.returncode == 0, done.stderr
    for name in ("response_tree.joblib", "response_metrics.json",
                 "response_confusion.png", "decision_tree.png"):
        assert (tmp_path / name).exists()
    assert json.loads((tmp_path / "response_metrics.json").read_text())["mode"] == "demo"


def test_demo_stops_when_an_action_is_rare(tmp_path):
    done = run_script("--demo", "--out", str(tmp_path), "--per-class", "5")
    assert done.returncode == 2
    assert not (tmp_path / "response_tree.joblib").exists()