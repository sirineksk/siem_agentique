<<<<<<< HEAD
"""Train the filter agent on the real windows (Step 5)."""
=======
"""Train the filter agent: flow-level Logistic Regression and Naive Bayes (Step 6).

Run from the project root:  python scripts/04_train_filter.py
Needs data/processed/windows_{train,val,test}.npz (Step 5).
Training uses all flows of the TRAIN windows, the threshold of each model is chosen
on the VAL flows (maximum F1), and the TEST flows are used once for the final report.
Outputs: models/filter_lr.joblib, models/filter_nb.joblib, models/filter_meta.json,
reports/filter_comparison.csv, reports/cm_logisticregression.png, reports/cm_gaussiannb.png
"""
import argparse
>>>>>>> 50c8f35b09efb68deb27d9100e076f69a09cd5f0
import json
import os
import sys
<<<<<<< HEAD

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
=======
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,  # noqa: E402
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.naive_bayes import GaussianNB  # noqa: E402

import config  # noqa: E402

MODEL_FILES = {"LogisticRegression": "filter_lr.joblib", "GaussianNB": "filter_nb.joblib"}


def load_flows(split, data_dir):
    """Return (flows, labels) of a split: shapes (n_windows * 10, F) and (n_windows * 10,)."""
    path = Path(data_dir) / f"windows_{split}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/03_make_windows.py first.")
    with np.load(path) as data:
        X, y_flows = data["X"], data["y_flows"]
    if X.ndim != 3 or y_flows.shape != X.shape[:2]:
        raise ValueError(f"{path.name}: X {X.shape} and y_flows {y_flows.shape} do not match")
    return X.reshape(-1, X.shape[2]), y_flows.reshape(-1)


def best_threshold(y_true, scores):
    """Return (threshold, F1) with the maximum F1 (a flow is an attack if score >= threshold)."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def evaluate(y_true, scores, threshold):
    """Accuracy, precision, recall, F1 and confusion matrix at a given threshold."""
    predicted = (scores >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=[0, 1]),
    }


def train_filter(data_dir, models_dir, reports_dir):
    """Train both models, choose thresholds on VAL, evaluate on TEST, save everything."""
    X_train, y_train = load_flows("train", data_dir)
    X_val, y_val = load_flows("val", data_dir)
    X_test, y_test = load_flows("test", data_dir)
    for name, labels in (("train", y_train), ("val", y_val)):
        if labels.min() == labels.max():
            raise ValueError(f"The {name} flows contain only one class")
    print(f"Flows: train {len(X_train)}, val {len(X_val)}, test {len(X_test)}, "
          f"features {X_train.shape[1]}")
    print(f"Attack flows: train {int(y_train.sum())}, val {int(y_val.sum())}, "
          f"test {int(y_test.sum())}")

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced",
                                                 random_state=config.SEED),
        "GaussianNB": GaussianNB(),
    }
    meta, rows = {}, []
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        threshold, val_f1 = best_threshold(y_val, model.predict_proba(X_val)[:, 1])
        result = evaluate(y_test, model.predict_proba(X_test)[:, 1], threshold)

        joblib.dump(model, Path(models_dir) / MODEL_FILES[name])
        meta[name] = {"best_threshold": threshold, "val_f1": val_f1,
                      "test_f1": result["f1"], "model_path": MODEL_FILES[name]}
        rows.append({"model": name, "threshold": threshold, "val_f1": val_f1,
                     "test_accuracy": result["accuracy"],
                     "test_precision": result["precision"],
                     "test_recall": result["recall"], "test_f1": result["f1"]})

        ConfusionMatrixDisplay(result["confusion_matrix"]).plot()
        plt.title(f"Confusion Matrix - {name} (test flows)")
        plt.savefig(Path(reports_dir) / f"cm_{name.lower()}.png")
        plt.close()
        print(f"  threshold={threshold:.4f}  val F1={val_f1:.4f}  test: "
              f"accuracy={result['accuracy']:.4f} precision={result['precision']:.4f} "
              f"recall={result['recall']:.4f} F1={result['f1']:.4f}")
        print("  confusion matrix [[TN, FP], [FN, TP]]:",
              result["confusion_matrix"].tolist())

    meta["chosen"] = max(models, key=lambda name: meta[name]["val_f1"])  # chosen on VAL only
    (Path(models_dir) / "filter_meta.json").write_text(json.dumps(meta, indent=4),
                                                       encoding="utf-8")
    pd.DataFrame(rows).to_csv(Path(reports_dir) / "filter_comparison.csv", index=False)
    print(f"Chosen model (highest VAL F1): {meta['chosen']}")


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Train the filter agent.")
    parser.add_argument("--data-dir", default=config.DATA_PROCESSED)
    parser.add_argument("--models-dir", default=config.MODELS_DIR)
    parser.add_argument("--reports-dir", default=config.REPORTS_DIR)
    args = parser.parse_args()
    Path(args.models_dir).mkdir(parents=True, exist_ok=True)
    Path(args.reports_dir).mkdir(parents=True, exist_ok=True)
    try:
        train_filter(args.data_dir, args.models_dir, args.reports_dir)
    except (FileNotFoundError, ValueError) as error:
        print("Cannot train the filter:", error)
        return 1
    print("Done.")
    return 0

>>>>>>> 50c8f35b09efb68deb27d9100e076f69a09cd5f0


if __name__ == "__main__":
    sys.exit(main())