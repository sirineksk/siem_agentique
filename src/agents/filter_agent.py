"""Filter agent: flow-level scores aggregated into one window score."""
import json
import os

import joblib
import numpy as np

import config  # match how the other modules import config
from src.agents.messages import AgentMessage

META_FILENAME = "filter_meta.json"
DEFAULT_MODEL = "LogisticRegression"


class FilterAgent:
    """Flow-level filter: scores each flow, then summarises a window."""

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

    def _score_flows(self, flows):
        """Return the attack probability of each flow, shape (n_flows,)."""
        return self.model.predict_proba(flows)[:, 1]

    def run(self, window_X, window_id) -> AgentMessage:
        """Score one window of shape (n_flows, F) and return an AgentMessage."""
        flows = np.asarray(window_X)
        scores = self._score_flows(flows)
        score = float(np.max(scores))
        return AgentMessage(
            window_id=str(window_id),
            agent="filter",
            score=score,
            label=int(score >= self.threshold),
            details={
                "max": score,
                "mean": float(np.mean(scores)),
                "flow_scores": [float(s) for s in scores],
                "n_flows": int(len(flows)),
                "n_suspicious": int(np.sum(scores >= self.threshold)),
                "threshold": float(self.threshold),
                "model": self.model_name,
            },
        )