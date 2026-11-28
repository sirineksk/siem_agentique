"""Train and evaluate the response decision tree (Step 8).

Run from the project root:
  python scripts/06_train_response.py --demo   fake data, outputs in a temp folder
  python scripts/06_train_response.py          real features (needs Steps 6 and 7)

Real mode reads data/processed/response_features_{val,test}.parquet (the five
features plus attack_cat), and recomputes them if they are older than the windows
or the models. The tree is trained on VAL and evaluated once on TEST.
Outputs: models/response_tree.joblib, reports/response_metrics.json,
reports/response_confusion.png, reports/decision_tree.png
"""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from src.agents.response_agent import (  # noqa: E402
    FEATURE_NAMES, action_counts, evaluate_tree, features_from_agents, make_labels,
    plot_confusion_png, plot_tree_png, rare_actions, save_metrics, train_tree)

# Fake centers (filter_mean, filter_max, rnn_score, ips, ports) per attack category
DEMO_CENTERS = {
    "Normal": [0.05, 0.10, 0.05, 1, 1],
    "Fuzzers": [0.30, 0.50, 0.35, 3, 10],
    "DoS": [0.60, 0.80, 0.65, 2, 3],
    "Exploits": [0.90, 0.97, 0.93, 5, 8],
}


def fake_features(per_class, seed):
    """Fake feature table with noise (for the demo mode only)."""
    rng = np.random.default_rng(seed)
    rows = []
    for category, center in DEMO_CENTERS.items():
        for _ in range(per_class):
            scores = np.clip(np.array(center[:3]) + rng.normal(0, 0.08, 3), 0, 1)
            counts = np.maximum(1, np.round(np.array(center[3:]) + rng.normal(0, 1, 2)))
            rows.append([*scores, *counts, category])
    return pd.DataFrame(rows, columns=[*FEATURE_NAMES, "attack_cat"])


def make_real_features(split):
    """Compute the five features of a split with the trained Filter and RNN agents."""
    from src.agents.filter_agent import FilterAgent
    from src.agents.rnn_agent import RNNAgent
    from src.pipeline import load_windows

    X, _, meta = load_windows(split)
    print(f"Computing the features of {len(X)} {split} windows with the real agents...")
    return features_from_agents(X, meta, FilterAgent(), RNNAgent())


def newest_input_time(split):
    """Latest modification time of the files the features of a split are computed from."""
    inputs = [config.DATA_PROCESSED / f"windows_{split}.npz",
              config.DATA_PROCESSED / f"windows_meta_{split}.parquet",
              config.MODELS_DIR / "filter_meta.json",
              config.MODELS_DIR / "rnn_meta.json"]
    return max(path.stat().st_mtime for path in inputs if path.exists())


def load_real(regenerate=False):
    """Read the VAL and TEST feature tables, computing and saving them first if needed.

    A saved table is reused only if it is newer than the windows and the trained
    Filter and RNN it comes from. Otherwise it is stale (made from an older split or
    older models) and is recomputed, so old results can never be reused silently.
    """
    tables = []
    for split in ("val", "test"):
        path = config.DATA_PROCESSED / f"response_features_{split}.parquet"
        stale = path.exists() and path.stat().st_mtime < newest_input_time(split)
        if regenerate or stale or not path.exists():
            if stale and not regenerate:
                print(f"{path.name} is older than the windows or the models: recomputing it.")
            make_real_features(split).to_parquet(path, index=False)
        table = pd.read_parquet(path)
        missing = [c for c in (*FEATURE_NAMES, "attack_cat") if c not in table.columns]
        if missing:
            raise ValueError(f"{path.name} lacks the columns: {missing}")
        tables.append(table)
    return tables


def main():
    """Train on VAL, evaluate on TEST, save the model, metrics and figures."""
    parser = argparse.ArgumentParser(description="Train the response tree.")
    parser.add_argument("--demo", action="store_true", help="use fake data")
    parser.add_argument("--out", help="demo only: output folder")
    parser.add_argument("--per-class", type=int, default=30, help="demo only")
    parser.add_argument("--allow-rare", action="store_true",
                        help="continue even if an action has fewer than 20 VAL windows")
    parser.add_argument("--regenerate", action="store_true",
                        help="real mode: recompute the features even if the files exist")
    args = parser.parse_args()

    if args.demo:
        val = fake_features(args.per_class, config.SEED)
        test = fake_features(args.per_class, config.SEED + 1)
        out = Path(args.out) if args.out else Path(tempfile.gettempdir()) / "response_demo"
        model_dir = report_dir = out
        print(f"DEMO MODE (fake data). Outputs in {out}")
    else:
        try:
            val, test = load_real(args.regenerate)
        except (FileNotFoundError, ValueError) as error:
            print(error)
            return 1
        model_dir, report_dir = config.MODELS_DIR, config.REPORTS_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    y_val, y_test = make_labels(val), make_labels(test)
    print("VAL windows per action:", action_counts(y_val))
    rare = rare_actions(y_val)
    if rare and not args.allow_rare:
        print(f"STOP: fewer than 20 VAL windows for {rare}. Report it to the team, "
              "then re-run with --allow-rare if you decide to continue.")
        return 2

    tree = train_tree(val, y_val)
    result = evaluate_tree(tree, test, y_test)
    result.update({"mode": "demo" if args.demo else "real",
                   "n_val": len(val), "n_test": len(test),
                   "val_support": action_counts(y_val)})

    joblib.dump(tree, model_dir / "response_tree.joblib")
    save_metrics(result, report_dir / "response_metrics.json")
    plot_confusion_png(result, report_dir / "response_confusion.png")
    plot_tree_png(tree, report_dir / "decision_tree.png")
    print(f"TEST accuracy={result['accuracy']:.3f}  macro-F1={result['macro_f1']:.3f}")
    print("Confusion matrix (rows = true, order =", result["labels"], "):")
    print(np.array(result["confusion_matrix"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())