"""Train the filter agent on the real windows (Step 5)."""
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from sklearn.naive_bayes import GaussianNB

import config


def load_split(split):
    """Return flow-level X (n_flows, F) and y (n_flows,) for 'train' or 'val'.

    ADAPT the directory and file names to what scripts/03_make_windows.py writes.
    """
    X = np.load(os.path.join(config.PROCESSED_DIR, f"X_{split}.npy"))          # (n_windows, 10, F)
    y = np.load(os.path.join(config.PROCESSED_DIR, f"y_flows_{split}.npy"))    # one label per flow
    return X.reshape(-1, X.shape[-1]), y.reshape(-1)


def find_best_threshold(model, X_val, y_val):
    """Find the threshold that maximizes the F1 score on the validation set."""
    probs = model.predict_proba(X_val)[:, 1]
    best_f1, best_thresh = -1.0, 0.5
    for thresh in np.arange(0.05, 0.96, 0.01):
        preds = (probs >= thresh).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, float(thresh)
    return best_thresh, best_f1


def train_filter():
    """Train both filters, pick the best on validation F1, save all artifacts."""
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    print(f"Train: {len(X_train)} flows, {y_train.mean():.2%} attacks, {X_train.shape[1]} features")
    print(f"Val:   {len(X_val)} flows, {y_val.mean():.2%} attacks")

    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        'GaussianNB': GaussianNB(),
    }
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.REPORTS_DIR, exist_ok=True)

    meta, comparison = {}, []
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        best_thresh, best_val_f1 = find_best_threshold(model, X_val, y_val)

        val_preds = (model.predict_proba(X_val)[:, 1] >= best_thresh).astype(int)
        cm = confusion_matrix(y_val, val_preds)

        model_filename = f"filter_{name.lower()}.joblib"
        joblib.dump(model, os.path.join(config.MODELS_DIR, model_filename))

        meta[name] = {
            "best_threshold": best_thresh,
            "val_f1": float(best_val_f1),
            "model_path": model_filename,   # filename only, no folder
        }
        comparison.append({
            "model": name, "threshold": best_thresh, "val_f1": float(best_val_f1),
            "n_train_flows": len(X_train), "n_val_flows": len(X_val),
        })

        ConfusionMatrixDisplay(confusion_matrix=cm).plot()
        plt.title(f"Confusion Matrix (validation) - {name}")
        plt.savefig(os.path.join(config.REPORTS_DIR, f"cm_{name.lower()}.png"))
        plt.close()
        print(f"{name}: threshold={best_thresh:.2f}, val F1={best_val_f1:.3f}")

    chosen = max(meta, key=lambda n: meta[n]["val_f1"])
    meta["chosen_model"] = chosen
    print(f"Chosen model: {chosen}")

    with open(os.path.join(config.MODELS_DIR, "filter_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4)
    pd.DataFrame(comparison).to_csv(os.path.join(config.REPORTS_DIR, "filter_comparison.csv"), index=False)
    print("Training complete!")


if __name__ == "__main__":
    train_filter()