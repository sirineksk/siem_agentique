"""Final evaluation on the TEST windows only (Step 12).

Run from the project root:
  python scripts/08_evaluate.py            also writes the metrics to the database
  python scripts/08_evaluate.py --no-db    files only

Nothing is trained or tuned here: models and thresholds come from the validation stage.
Needs windows_test.* (Step 5) and the trained Filter, RNN and response tree.
Outputs: reports/metrics.json, reports/per_category_recall.csv, evaluation_metrics rows.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

import config  # noqa: E402
from src.agents.filter_agent import FilterAgent  # noqa: E402
from src.agents.response_agent import (  # noqa: E402
    FEATURE_NAMES, ResponseAgent, evaluate_tree, features_from_agents, make_labels)
from src.agents.rnn_agent import RNNAgent  # noqa: E402
from src.database import db  # noqa: E402
from src.evaluation import (  # noqa: E402
    binary_metrics, macro_metrics, per_category_recall, summary_table)
from src.pipeline import load_windows  # noqa: E402


def evaluate_filter_models(flows, flow_labels):
    """Flow-level metrics of every saved filter model, with the thresholds chosen on VAL."""
    meta = json.loads((config.MODELS_DIR / "filter_meta.json").read_text(encoding="utf-8"))
    results = {}
    for name, info in meta.items():
        if not isinstance(info, dict):
            continue
        file_name = info["model_path"].replace("\\", "/").split("/")[-1]
        model = joblib.load(config.MODELS_DIR / file_name)
        threshold = float(info["best_threshold"])
        scores = model.predict_proba(flows)[:, 1]
        results[f"Filter {name}"] = {"level": "flow", "threshold": threshold,
                                     **binary_metrics(flow_labels, scores >= threshold)}
    return results


def evaluate_all():
    """Compute every metric on the TEST windows; return (results, per-category table, y)."""
    X, y, meta = load_windows("test")
    with np.load(config.DATA_PROCESSED / "windows_test.npz") as data:
        y_flows = data["y_flows"]
    results = evaluate_filter_models(X.reshape(-1, X.shape[2]), y_flows.reshape(-1))

    rnn_agent = RNNAgent()
    table = features_from_agents(X, meta, FilterAgent(), rnn_agent)
    results["RNN"] = {"level": "window", "threshold": float(rnn_agent.threshold),
                      **binary_metrics(y, table["rnn_score"].to_numpy() >= rnn_agent.threshold)}

    tree = ResponseAgent.load().model
    true_actions = make_labels(meta)
    actions = np.asarray(tree.predict(table[FEATURE_NAMES]), dtype=object)
    detail = evaluate_tree(tree, table, true_actions)
    results["Response tree"] = {"level": "window, 4 actions",
                                **macro_metrics(true_actions, actions),
                                "confusion_matrix": detail["confusion_matrix"],
                                "labels": detail["labels"], "support": detail["support"]}
    results["End-to-end system"] = {"level": "window",
                                    **binary_metrics(y, actions != "ALLOW")}
    return results, per_category_recall(meta["attack_cat"], actions), y


def check_saved(results):
    """Compare with the numbers saved by the training scripts (they must agree)."""
    notes = []
    rnn_meta = config.MODELS_DIR / "rnn_meta.json"
    if rnn_meta.exists():
        saved = json.loads(rnn_meta.read_text(encoding="utf-8"))["test_confusion_matrix"]
        same = saved == results["RNN"]["confusion_matrix"]
        notes.append(f"RNN confusion matrix {'matches' if same else 'DIFFERS from'} rnn_meta.json")
    response = config.REPORTS_DIR / "response_metrics.json"
    if response.exists():
        saved = json.loads(response.read_text(encoding="utf-8"))["macro_f1"]
        same = abs(saved - results["Response tree"]["f1"]) < 1e-9
        notes.append(f"Tree macro-F1 {'matches' if same else 'DIFFERS from'} response_metrics.json")
    return notes


def save_to_database(results):
    """Add one evaluation_metrics row per component to a new database run."""
    engine = db.get_engine()
    db.init_db(engine)
    run_id = db.start_run("UNSW-NB15", config.SEED, engine=engine,
                          notes="final evaluation on TEST")
    try:
        for name, r in results.items():
            db.save_metric(run_id, name, "test", accuracy=r["accuracy"],
                           precision_score=r["precision"], recall_score=r["recall"],
                           f1_score=r["f1"], engine=engine)
    except Exception:
        db.finish_run(run_id, "failed", engine=engine)
        raise
    db.finish_run(run_id, "finished", engine=engine)
    return run_id


def main():
    """Evaluate on TEST, save the files, print the summary, then write to the database."""
    parser = argparse.ArgumentParser(description="Final evaluation on the TEST windows.")
    parser.add_argument("--no-db", action="store_true", help="do not write to the database")
    parser.add_argument("--reports-dir", default=config.REPORTS_DIR)
    args = parser.parse_args()

    try:
        results, per_category, y = evaluate_all()
    except (FileNotFoundError, RuntimeError, ValueError, KeyError) as error:
        print("Cannot evaluate:", error)
        return 1
    notes = check_saved(results)

    reports = Path(args.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    payload = {"split": "test", "n_windows": int(len(y)), "n_attack_windows": int(y.sum()),
               "end_to_end_rule": "a window is predicted as an attack when its action is not ALLOW",
               "results": results,
               "per_category_recall": json.loads(per_category.to_json(orient="records")),
               "checks": notes}
    (reports / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    per_category.to_csv(reports / "per_category_recall.csv", index=False)

    print(f"TEST only: {len(y)} windows, {int(y.sum())} attack windows. Nothing was tuned here.")
    print("The response tree row is macro-averaged over the actions present in TEST.\n")
    print(summary_table(results))
    print("\nRecall per attack category (detected = action other than ALLOW):")
    print(per_category.to_string(index=False, float_format=lambda v: f"{v:.4f}", na_rep="n/a"))
    for note in notes:
        print("Check:", note)
    print(f"\nSaved: {reports / 'metrics.json'} and {reports / 'per_category_recall.csv'}")

    if not args.no_db:
        try:
            run_id = save_to_database(results)
        except (SQLAlchemyError, RuntimeError) as error:
            print("Files are saved, but the database step failed:", error)
            return 1
        print(f"evaluation_metrics: {len(results)} rows added to run {run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())