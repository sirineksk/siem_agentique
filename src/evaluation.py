"""Metrics helpers for the final evaluation (Step 12)."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from config import ACTIONS, ATTACK_ACTION_MAP


def binary_metrics(y_true, y_pred) -> dict:
    """Accuracy, precision, recall, F1, false alarm rate and [[TN, FP], [FN, TP]]."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    if y_true.size == 0 or y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must be non-empty and of the same length")
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_alarm_rate": float(fp / (fp + tn)) if fp + tn else None,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "n": int(y_true.size),
        "n_attacks": int(y_true.sum()),
    }


def macro_metrics(y_true, y_pred, labels=ACTIONS) -> dict:
    """Accuracy and macro precision/recall/F1 over the classes present in y_true."""
    y_true, y_pred = list(y_true), list(y_pred)
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and of the same length")
    seen = set(y_true)
    present = [label for label in labels if label in seen]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, labels=present,
                                           average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, labels=present,
                                     average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, labels=present,
                             average="macro", zero_division=0)),
    }


def per_category_recall(attack_cat, predicted_action) -> pd.DataFrame:
    """Detection recall (action other than ALLOW) and correct-action rate per attack category.

    Categories with no window give n_windows = 0 and empty rates, never an invented value.
    """
    cats = np.asarray(attack_cat, dtype=object)
    actions = np.asarray(predicted_action, dtype=object)
    if cats.shape != actions.shape:
        raise ValueError("attack_cat and predicted_action must have the same length")
    unknown = set(cats) - set(ATTACK_ACTION_MAP)
    if unknown:
        raise ValueError(f"Unknown attack categories: {sorted(unknown)}")
    rows = []
    for category, expected in ATTACK_ACTION_MAP.items():
        if category == "Normal":
            continue
        mask = cats == category
        n = int(mask.sum())
        detected = int((actions[mask] != "ALLOW").sum())
        correct = int((actions[mask] == expected).sum())
        rows.append({"attack_cat": category, "n_windows": n, "detected": detected,
                     "recall": detected / n if n else None,
                     "correct_action_rate": correct / n if n else None})
    return pd.DataFrame(rows)


def summary_table(results: dict) -> str:
    """Clean text table of the main metrics, ready to paste in the report."""
    rows = [{"component": name, "level": r["level"], "accuracy": r["accuracy"],
             "precision": r["precision"], "recall": r["recall"], "f1": r["f1"]}
            for name, r in results.items()]
    return pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}")