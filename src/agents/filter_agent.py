"""Filter agent: flow-level scores aggregated into one window score."""
import json
<<<<<<< HEAD
import os
=======
>>>>>>> 50c8f35b09efb68deb27d9100e076f69a09cd5f0

import joblib
import numpy as np

<<<<<<< HEAD
import config  # match how the other modules import config
from src.agents.messages import AgentMessage

META_FILENAME = "filter_meta.json"
DEFAULT_MODEL = "LogisticRegression"
=======
import config
from src.agents.messages import AgentMessage

META_FILE = "filter_meta.json"
>>>>>>> 50c8f35b09efb68deb27d9100e076f69a09cd5f0


class FilterAgent:
    """Flow-level filter: scores each flow, then summarises a window."""

<<<<<<< HEAD
    def __init__(self, model_path=None, threshold=None, model_name=None):
        """Load the chosen model and its threshold from models/filter_meta.json."""
        meta = {}
        meta_path = os.path.join(config.MODELS_DIR, META_FILENAME)
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        if model_name is None:
            model_name = meta.get("chosen_model", DEFAULT_MODEL)
        info = meta.get(model_name, {})
        if model_path is None:
            filename = info.get("model_path",
                                f"filter_{model_name.lower()}.joblib")
            model_path = os.path.join(config.MODELS_DIR, filename)
        self.model_name = model_name
        self.model = joblib.load(model_path)
        self.threshold = (info.get("best_threshold", 0.5)
                          if threshold is None else threshold)
=======
    def __init__(self, model_path: str | None = None, threshold: float | None = None):
        """Load a trained model and its decision threshold.

        Without arguments, the chosen model and its threshold are read from
        models/filter_meta.json (chosen = highest validation F1, unless the file
        has a 'chosen' entry). With model_path, that file is used and the
        threshold defaults to 0.5.
        """
        if model_path is None:
            model_path, meta_threshold = self._from_meta()
            if threshold is None:
                threshold = meta_threshold
        self.model = joblib.load(model_path)
        self.threshold = 0.5 if threshold is None else float(threshold)

    @staticmethod
    def _from_meta():
        """Return (model file, threshold) of the chosen model in filter_meta.json."""
        meta_path = config.MODELS_DIR / META_FILE
        if not meta_path.exists():
            raise FileNotFoundError(
                f"{meta_path} not found: run 'python scripts/04_train_filter.py' first.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        entries = {name: info for name, info in meta.items() if isinstance(info, dict)}
        if not entries:
            raise ValueError(f"{meta_path} has no model entry")
        chosen = meta.get("chosen")
        if chosen is None:
            chosen = max(entries, key=lambda name: entries[name]["val_f1"])
        if chosen not in entries:
            raise ValueError(f"The chosen model {chosen!r} is not in {meta_path}")
        info = entries[chosen]
        # only the file name is used, so absolute paths from another machine do not matter
        file_name = info["model_path"].replace("\\", "/").split("/")[-1]
        return config.MODELS_DIR / file_name, float(info["best_threshold"])
>>>>>>> 50c8f35b09efb68deb27d9100e076f69a09cd5f0

    def _score_flows(self, flows):
        """Return the attack probability of each flow, shape (n_flows,)."""
        return self.model.predict_proba(flows)[:, 1]

<<<<<<< HEAD
    def run(self, window_X, window_id) -> AgentMessage:
        """Score one window of shape (n_flows, F) and return an AgentMessage."""
        flows = np.asarray(window_X)
        scores = self._score_flows(flows)
        score = float(np.max(scores))
=======
    def score_windows(self, windows) -> np.ndarray:
        """Flow scores of many windows at once: (n, n_flows, F) -> (n, n_flows)."""
        windows = np.asarray(windows)
        if windows.ndim != 3:
            raise ValueError("windows must have shape (n, n_flows, n_features), "
                             f"got {windows.shape}")
        n, n_flows, n_features = windows.shape
        return self._score_flows(windows.reshape(-1, n_features)).reshape(n, n_flows)

    def predict(self, window_id: str, window) -> AgentMessage:
        """Score one window of flows and return an AgentMessage.

        The window score is the score of its most suspicious flow.
        Uses only the original AgentMessage fields.
        """
        flows = np.asarray(window)
        if flows.ndim != 2 or len(flows) == 0:
            raise ValueError(f"window must have shape (n_flows, n_features), got {flows.shape}")
        flow_scores = self._score_flows(flows)
        score = float(np.max(flow_scores))
        label = int(score >= self.threshold)
        n_suspicious = int(np.sum(flow_scores >= self.threshold))

>>>>>>> 50c8f35b09efb68deb27d9100e076f69a09cd5f0
        return AgentMessage(
            window_id=str(window_id),
            agent="filter",
            score=score,
            label=int(score >= self.threshold),
            details={
<<<<<<< HEAD
                "max": score,
                "mean": float(np.mean(scores)),
                "flow_scores": [float(s) for s in scores],
=======
                "flow_scores": [float(s) for s in flow_scores],
                "mean": float(np.mean(flow_scores)),
                "max": score,
>>>>>>> 50c8f35b09efb68deb27d9100e076f69a09cd5f0
                "n_flows": int(len(flows)),
                "n_suspicious": int(np.sum(scores >= self.threshold)),
                "threshold": float(self.threshold),
                "model": self.model_name,
            },
        )

    def run(self, window_X, window_id: str) -> AgentMessage:
        """Score one window of shape (n_flows, n_features); the interface of the spec."""
        return self.predict(window_id=window_id, window=window_X)