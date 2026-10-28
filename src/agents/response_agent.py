"""Response agent: a decision tree that chooses one action per window."""
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.tree import DecisionTreeClassifier

from config import ACTIONS, ATTACK_ACTION_MAP, MODELS_DIR, SEED
from src.agents.messages import ResponseDecision

# The five features of the tree, always in this order (technical spec, 4.3)
FEATURE_NAMES = ["filter_mean", "filter_max", "rnn_score",
                 "unique_dst_ips", "unique_dst_ports"]

MODEL_PATH = MODELS_DIR / "response_tree.joblib"


def build_tree() -> DecisionTreeClassifier:
    """Return the untrained decision tree with the agreed parameters."""
    return DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                  random_state=SEED)


def action_label(attack_cat: str) -> str:
    """Return the action label of a window from its attack category."""
    try:
        return ATTACK_ACTION_MAP[attack_cat]
    except KeyError:
        raise ValueError(f"Unknown attack category {attack_cat!r}. "
                         f"Known: {sorted(ATTACK_ACTION_MAP)}") from None


class ResponseAgent:
    """Chooses one action from the five features of a window."""

    def __init__(self, model: DecisionTreeClassifier):
        """Keep a trained tree whose classes are all valid actions."""
        unknown = set(model.classes_) - set(ACTIONS)
        if unknown:
            raise ValueError(f"The tree predicts unknown actions: {sorted(unknown)}")
        self.model = model

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "ResponseAgent":
        """Load a saved tree (response_tree.joblib)."""
        return cls(joblib.load(path))

    @staticmethod
    def _check_features(features: dict) -> dict:
        """Return the five values as floats, or raise if one is missing/invalid."""
        missing = [name for name in FEATURE_NAMES if name not in features]
        if missing:
            raise ValueError(f"Missing features: {missing}")
        values = {name: float(features[name]) for name in FEATURE_NAMES}
        bad = [name for name, value in values.items() if not math.isfinite(value)]
        if bad:
            raise ValueError(f"Non-finite values for: {bad}")
        return values

    @staticmethod
    def _reason(action: str, values: dict) -> str:
        """Short text built from the action and the main feature values."""
        return (f"Predicted {action}: filter_max={values['filter_max']:.2f}, "
                f"rnn_score={values['rnn_score']:.2f}, "
                f"unique_dst_ips={values['unique_dst_ips']:.0f}, "
                f"unique_dst_ports={values['unique_dst_ports']:.0f}")

    def run(self, features: dict, window_id: str, srcip: str,
            target_host: str) -> ResponseDecision:
        """Choose the action for one window."""
        values = self._check_features(features)
        row = pd.DataFrame([values], columns=FEATURE_NAMES)
        action = str(self.model.predict(row)[0])
        return ResponseDecision(window_id=window_id, action=action,
                                reason=self._reason(action, values),
                                features=values, srcip=srcip,
                                target_host=target_host)


MIN_WINDOWS_PER_ACTION = 20  # the spec asks to report actions rarer than this


def window_features(filter_mean, filter_max, rnn_score,
                    unique_dst_ips, unique_dst_ports) -> dict:
    """Feature dictionary of one window (the names are fixed in one place)."""
    values = [filter_mean, filter_max, rnn_score, unique_dst_ips, unique_dst_ports]
    return dict(zip(FEATURE_NAMES, values))


def make_feature_table(filter_mean, filter_max, rnn_score,
                       meta: pd.DataFrame) -> pd.DataFrame:
    """Feature table (one row per window) from agent scores and windows meta."""
    table = pd.DataFrame({
        "filter_mean": np.asarray(filter_mean, dtype=float),
        "filter_max": np.asarray(filter_max, dtype=float),
        "rnn_score": np.asarray(rnn_score, dtype=float),
        "unique_dst_ips": meta["unique_dst_ips"].to_numpy(dtype=float),
        "unique_dst_ports": meta["unique_dst_ports"].to_numpy(dtype=float),
    })[FEATURE_NAMES]
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("The feature table contains NaN or infinite values")
    return table


def make_labels(meta: pd.DataFrame) -> list:
    """Action label of each window from its attack category."""
    return [action_label(category) for category in meta["attack_cat"]]


def action_counts(labels) -> dict:
    """Number of windows per action, in the order of ACTIONS."""
    labels = list(labels)
    return {action: labels.count(action) for action in ACTIONS}


def rare_actions(labels, minimum: int = MIN_WINDOWS_PER_ACTION) -> list:
    """Actions that have fewer than `minimum` windows."""
    return [a for a, n in action_counts(labels).items() if n < minimum]


def train_tree(features: pd.DataFrame, labels) -> DecisionTreeClassifier:
    """Train the decision tree (to be called on VALIDATION windows only)."""
    return build_tree().fit(features[FEATURE_NAMES], list(labels))


def evaluate_tree(tree, features: pd.DataFrame, labels) -> dict:
    """Accuracy, macro-F1 and confusion matrix, ordered as ACTIONS.

    Macro-F1 is averaged over the actions that exist in `labels`.
    Use it on TEST windows only, once, at the end.
    """
    labels = list(labels)
    predicted = tree.predict(features[FEATURE_NAMES])
    present = [a for a in ACTIONS if a in labels]
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, labels=present,
                                   average="macro", zero_division=0)),
        "labels": list(ACTIONS),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=ACTIONS).tolist(),
        "support": action_counts(labels),
    }


def save_metrics(result: dict, path: Path) -> None:
    """Write the evaluation result as a JSON file."""
    Path(path).write_text(json.dumps(result, indent=2), encoding="utf-8")


def plot_tree_png(tree, path: Path) -> None:
    """Draw the decision tree (with feature names) and save it as PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.tree import plot_tree

    fig = plt.figure(figsize=(22, 10))
    plot_tree(tree, feature_names=FEATURE_NAMES, class_names=list(tree.classes_),
              filled=True, rounded=True, fontsize=8)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_png(result: dict, path: Path) -> None:
    """Draw the confusion matrix (rows = true action) and save it as PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = np.array(result["confusion_matrix"])
    labels = result["labels"]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted action")
    ax.set_ylabel("True action")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def features_from_agents(X, meta: pd.DataFrame, filter_agent, rnn_agent) -> pd.DataFrame:
    """Five tree features of many windows, computed with the trained agents.

    X: scaled windows (n, 10, F). meta: windows_meta of the same split, same order.
    filter_agent needs score_windows(X) -> (n, 10); rnn_agent needs score(X) -> (n,).
    Returns window_id, srcip, attack_cat and the five features (FEATURE_NAMES).
    """
    X = np.asarray(X)
    if len(X) != len(meta):
        raise ValueError(f"{len(X)} windows but {len(meta)} meta rows")
    flow_scores = np.asarray(filter_agent.score_windows(X), dtype=float)
    rnn_scores = np.asarray(rnn_agent.score(X), dtype=float)
    if flow_scores.shape != X.shape[:2] or rnn_scores.shape != (len(X),):
        raise ValueError("Unexpected score shapes returned by the agents")
    table = make_feature_table(flow_scores.mean(axis=1), flow_scores.max(axis=1),
                               rnn_scores, meta)
    table.insert(0, "attack_cat", meta["attack_cat"].to_numpy())
    table.insert(0, "srcip", meta["srcip"].to_numpy())
    table.insert(0, "window_id", meta["window_id"].to_numpy())
    return table