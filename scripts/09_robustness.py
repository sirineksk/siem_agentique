"""Robustness checks (extra step: it changes no saved model and no existing report).

Run from the project root:  python scripts/09_robustness.py
Options: --seeds N (RNN trainings with different seeds, default 5), --skip-rnn, --skip-filter

Part A  trains the RNN N times (seeds 42, 43, ...) exactly like script 05 and gives the
        mean and the spread of the test metrics, instead of a single run.
Part B  retrains the logistic regression WITHOUT the TTL features sttl, dttl and
        ct_state_ttl, which are known to separate the UNSW-NB15 attacks very easily,
        and compares it with the full model of script 04.
Needs the outputs of scripts/03 and 04. Output: reports/robustness.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score, precision_score, recall_score  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

import config  # noqa: E402
from src.agents.rnn_agent import best_threshold, build_model  # noqa: E402

TTL_FEATURES = ("sttl", "dttl", "ct_state_ttl")


def load(split):
    """Return the arrays of one split of windows."""
    return np.load(config.DATA_PROCESSED / f"windows_{split}.npz")


def scores_of(y_true, predicted):
    """Precision, recall and F1 of the attack class."""
    return {"precision": float(precision_score(y_true, predicted, zero_division=0)),
            "recall": float(recall_score(y_true, predicted, zero_division=0)),
            "f1": float(f1_score(y_true, predicted, zero_division=0))}


def rnn_seeds(n_seeds, epochs=15):
    """Part A: train the RNN with several seeds and summarise the test metrics."""
    from tensorflow import keras

    train, val, test = load("train"), load("val"), load("test")
    X_train, y_train = train["X"], train["y"].astype("float32")
    X_val, y_val = val["X"], val["y"].astype("float32")
    X_test, y_test = test["X"], test["y"].astype("float32")
    weights = compute_class_weight("balanced", classes=np.array([0.0, 1.0]), y=y_train)
    class_weight = {0: float(weights[0]), 1: float(weights[1])}

    runs = []
    for k in range(n_seeds):
        seed = config.SEED + k
        keras.utils.set_random_seed(seed)
        model = build_model(X_train.shape[-1])
        model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epochs,
                  batch_size=256, class_weight=class_weight, verbose=0,
                  callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                           restore_best_weights=True)])
        threshold, val_f1 = best_threshold(y_val, model.predict(X_val, batch_size=1024, verbose=0).ravel())
        predicted = (model.predict(X_test, batch_size=1024, verbose=0).ravel() >= threshold).astype(int)
        result = {"seed": seed, "threshold": threshold, "val_f1": val_f1, **scores_of(y_test, predicted)}
        runs.append(result)
        print(f"  seed {seed}: threshold={threshold:.3f}  test precision={result['precision']:.4f} "
              f"recall={result['recall']:.4f} F1={result['f1']:.4f}")

    summary = {}
    for name in ("precision", "recall", "f1"):
        values = np.array([run[name] for run in runs])
        summary[name] = {"mean": float(values.mean()),
                         "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                         "min": float(values.min()), "max": float(values.max())}
    print(f"RNN over {n_seeds} seeds, test F1: mean {summary['f1']['mean']:.4f}, "
          f"std {summary['f1']['std']:.4f}, min {summary['f1']['min']:.4f}, max {summary['f1']['max']:.4f}")
    return {"runs": runs, "summary": summary}


def flows_of(split):
    """Return the flows (n_windows * 10, F) and their labels for one split."""
    data = load(split)
    X, y = data["X"], data["y_flows"]
    return X.reshape(-1, X.shape[2]), y.reshape(-1)


def filter_without_ttl():
    """Part B: logistic regression without the TTL features, same settings as script 04."""
    names = json.loads((config.MODELS_DIR / "feature_columns.json").read_text(encoding="utf-8"))
    missing = [c for c in TTL_FEATURES if c not in names]
    if missing:
        raise ValueError(f"Features not found in feature_columns.json: {missing}")
    keep = [i for i, name in enumerate(names) if name not in TTL_FEATURES]
    X_train, y_train = flows_of("train")
    X_val, y_val = flows_of("val")
    X_test, y_test = flows_of("test")
    print(f"  {len(names)} features -> {len(keep)} (removed {', '.join(TTL_FEATURES)}); training...")
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=config.SEED)
    model.fit(X_train[:, keep], y_train)
    threshold, val_f1 = best_threshold(y_val, model.predict_proba(X_val[:, keep])[:, 1])
    predicted = (model.predict_proba(X_test[:, keep])[:, 1] >= threshold).astype(int)
    without = {"threshold": threshold, "val_f1": val_f1, **scores_of(y_test, predicted)}

    table = pd.read_csv(config.REPORTS_DIR / "filter_comparison.csv")
    row = table[table["model"] == "LogisticRegression"].iloc[0]
    full = {"threshold": float(row["threshold"]), "val_f1": float(row["val_f1"]),
            "precision": float(row["test_precision"]), "recall": float(row["test_recall"]),
            "f1": float(row["test_f1"])}
    print(f"  with all features   : precision={full['precision']:.4f} recall={full['recall']:.4f} F1={full['f1']:.4f}")
    print(f"  without TTL features: precision={without['precision']:.4f} recall={without['recall']:.4f} F1={without['f1']:.4f}")
    return {"removed": list(TTL_FEATURES), "full_model": full, "without_ttl": without}


def main():
    """Run the requested checks and write reports/robustness.json."""
    parser = argparse.ArgumentParser(description="Robustness checks.")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--skip-rnn", action="store_true")
    parser.add_argument("--skip-filter", action="store_true")
    args = parser.parse_args()
    out_path = config.REPORTS_DIR / "robustness.json"
    result = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    if not args.skip_rnn:
        print(f"Part A: RNN with {args.seeds} seeds")
        result["rnn_seeds"] = rnn_seeds(args.seeds)
    if not args.skip_filter:
        print("Part B: filter without the TTL features")
        result["filter_without_ttl"] = filter_without_ttl()
    config.REPORTS_DIR.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
