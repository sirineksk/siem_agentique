"""Test of the filter training script on tiny fake windows (temporary folders)."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

import config
from src.agents.filter_agent import FilterAgent
from src.agents.messages import AgentMessage

SCRIPT = config.PROJECT_ROOT / "scripts" / "04_train_filter.py"
PNG_SIGNATURE = b"\x89PNG"


def write_windows(folder, seed=0):
    """Fake separable windows: attack flows are shifted in the second feature."""
    rng = np.random.default_rng(seed)
    for split in ("train", "val", "test"):
        X = rng.normal(size=(40, 10, 5)).astype("float32")
        y_flows = (X[:, :, 0] > 0.5).astype("int8")
        X[:, :, 1] += 2 * y_flows
        np.savez(folder / f"windows_{split}.npz", X=X, y=y_flows.max(axis=1),
                 y_flows=y_flows, window_ids=np.array([f"w{i}" for i in range(40)]))


def run_script(data, models, reports):
    """Run the training script in a separate process."""
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--data-dir", str(data), "--models-dir", str(models),
         "--reports-dir", str(reports)],
        cwd=config.PROJECT_ROOT, capture_output=True, text=True, timeout=180)


def test_training_creates_models_meta_and_reports(tmp_path):
    data, models, reports = tmp_path / "data", tmp_path / "models", tmp_path / "reports"
    data.mkdir()
    write_windows(data)
    done = run_script(data, models, reports)
    assert done.returncode == 0, done.stdout + done.stderr

    meta = json.loads((models / "filter_meta.json").read_text())
    names = {"LogisticRegression", "GaussianNB"}
    assert set(meta) == names | {"chosen"}
    assert meta["chosen"] == max(names, key=lambda n: meta[n]["val_f1"])
    for name in names:  # only file names, no absolute paths
        assert "/" not in meta[name]["model_path"] and "\\" not in meta[name]["model_path"]
        assert (models / meta[name]["model_path"]).exists()
    comparison = pd.read_csv(reports / "filter_comparison.csv")
    assert set(comparison["model"]) == names
    for name in ("cm_logisticregression.png", "cm_gaussiannb.png"):
        assert (reports / name).read_bytes().startswith(PNG_SIGNATURE)

    chosen = meta[meta["chosen"]]
    agent = FilterAgent(model_path=str(models / chosen["model_path"]),
                        threshold=chosen["best_threshold"])
    message = agent.run(np.random.rand(10, 5), "w1")
    assert isinstance(message, AgentMessage)
    assert len(message.details["flow_scores"]) == 10


def test_missing_windows_are_reported(tmp_path):
    done = run_script(tmp_path, tmp_path / "models", tmp_path / "reports")
    assert done.returncode == 1
    assert "03_make_windows" in done.stdout