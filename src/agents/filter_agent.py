"""Filter agent: flow-level scores aggregated into one window score."""
import joblib
import numpy as np

from src.agents.messages import AgentMessage


class FilterAgent:
    """Flow-level filter: scores each flow, then summarises a window."""

    def __init__(self, model_path: str, threshold: float = 0.5):
        """Initialize the filter agent with a trained model and decision threshold."""
        self.model = joblib.load(model_path)
        self.threshold = threshold

    def _score_flows(self, flows: np.ndarray) -> np.ndarray:
        """Return the attack probability of each flow, shape (n_flows,)."""
        return self.model.predict_proba(flows)[:, 1]

    def predict(self, window_id: str, window) -> AgentMessage:
        """Score one window of flows and return an AgentMessage.

        The window score is the score of its most suspicious flow.
        Uses only the original AgentMessage fields.
        """
        flows = np.asarray(window)
        flow_scores = self._score_flows(flows)
        score = float(np.max(flow_scores))
        label = int(score >= self.threshold)
        n_suspicious = int(np.sum(flow_scores >= self.threshold))

        return AgentMessage(
            window_id=window_id,
            agent="filter",
            score=score,
            label=label,
            details={
                "n_flows": int(len(flows)),
                "n_suspicious": n_suspicious,
                "threshold": float(self.threshold),
            },
        )