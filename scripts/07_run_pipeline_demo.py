"""Run the pipeline on a batch of windows and check the database (Step 9).

Run from the project root:
  python scripts/07_run_pipeline_demo.py --demo   fake agents and data, temporary SQLite
  python scripts/07_run_pipeline_demo.py          real agents, windows and PostgreSQL

Real mode needs Steps 4-7 (windows, Filter, RNN) and a trained response tree.
"""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

import config  # noqa: E402
from src.agents.messages import AgentMessage  # noqa: E402
from src.agents.response_agent import (  # noqa: E402
    ResponseAgent, make_feature_table, make_labels, train_tree)
from src.database import db  # noqa: E402
from src.pipeline import MIN_ATTACK_WINDOWS, SIEMPipeline  # noqa: E402
from src.simulation.network_sim import NetworkSimulator  # noqa: E402

# Fake windows: score level and (unique_dst_ips, unique_dst_ports) per attack category
DEMO_LEVELS = {"Normal": 0.05, "Fuzzers": 0.35, "DoS": 0.65, "Exploits": 0.93}
DEMO_DST = {"Normal": (1, 1), "Fuzzers": (3, 10), "DoS": (2, 3), "Exploits": (5, 8)}
DEMO_COUNTS = {"Normal": 270, "Fuzzers": 10, "DoS": 10, "Exploits": 10}


class FakeFilter:
    """Fake filter agent: the whole window is filled with one score level."""

    def run(self, window_X, window_id):
        """Score the window: the level is the mean of the fake window."""
        level = float(np.mean(window_X))
        scores = [0.8 * level] * 9 + [level]
        details = {"flow_scores": scores, "mean": float(np.mean(scores)), "max": level}
        return AgentMessage(window_id, "filter", level, int(level >= 0.5), details)


class FakeRNN:
    """Fake RNN agent: the score is the level of the window."""

    def run(self, window_X, window_id):
        """Score the window: the level is the mean of the fake window."""
        level = float(np.mean(window_X))
        return AgentMessage(window_id, "rnn", level, int(level >= 0.5), {"threshold": 0.5})


def make_demo_files(folder, seed):
    """Write fake windows_test.npz and windows_meta_test.parquet; return levels and meta."""
    rng = np.random.default_rng(seed)
    cats = rng.permutation([c for c, n in DEMO_COUNTS.items() for _ in range(n)])
    levels = np.clip([DEMO_LEVELS[c] for c in cats] + rng.normal(0, 0.04, len(cats)), 0, 1)
    y = (cats != "Normal").astype("int8")
    ids = np.array([f"w{i:06d}" for i in range(1, len(cats) + 1)])
    X = np.broadcast_to(levels[:, None, None], (len(cats), 10, 4)).astype("float32")
    np.savez(folder / "windows_test.npz", X=X, y=y,
             y_flows=np.repeat(y[:, None], 10, axis=1), window_ids=ids)
    meta = pd.DataFrame({
        "window_id": ids,
        "srcip": [f"175.45.176.{i % 250}" for i in range(len(cats))],
        "attack_cat": cats,
        "unique_dst_ips": [DEMO_DST[c][0] for c in cats],
        "unique_dst_ports": [DEMO_DST[c][1] for c in cats],
        "dstip_main": [f"149.171.126.{i % 10}" for i in range(len(cats))],
    })
    meta.to_parquet(folder / "windows_meta_test.parquet", index=False)
    return levels, meta


def fake_response_agent(levels, meta):
    """Train a response tree on the fake windows (matches the fake filter: mean = 0.82 * max)."""
    features = make_feature_table(0.82 * levels, levels, levels, meta)
    return ResponseAgent(train_tree(features, make_labels(meta)))


def row_counts(engine):
    """Rows in detection_results and response_actions."""
    return (db.count_rows("detection_results", engine=engine),
            db.count_rows("response_actions", engine=engine))


def main():
    """Process a batch, then compare the database row counts with the windows."""
    parser = argparse.ArgumentParser(description="Run the SIEM pipeline on a batch.")
    parser.add_argument("--demo", action="store_true", help="use fake agents and data")
    parser.add_argument("--out", help="demo only: output folder")
    parser.add_argument("--split", default="test")
    parser.add_argument("--n", type=int, default=100, help="number of windows")
    args = parser.parse_args()

    try:
        if args.demo:
            out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="pipeline_demo_"))
            out.mkdir(parents=True, exist_ok=True)
            levels, meta = make_demo_files(out, config.SEED)
            engine = db.get_engine(f"sqlite:///{(out / 'demo.db').as_posix()}")
            agents = {"filter_agent": FakeFilter(), "rnn_agent": FakeRNN(),
                      "response_agent": fake_response_agent(levels, meta)}
            data_dir, image_dir = out, out
            print(f"DEMO MODE (fake agents and data). Outputs in {out}")
        else:
            engine, agents, data_dir = db.get_engine(), {}, None
            image_dir = config.REPORTS_DIR
        db.init_db(engine)
        before = row_counts(engine)
        simulator = NetworkSimulator()
        simulator.draw(Path(image_dir) / "network_before.png", "Network before the batch")
        pipeline = SIEMPipeline(engine=engine, simulator=simulator, **agents)
        summary = pipeline.run_batch(split=args.split, n=args.n, data_dir=data_dir)
        simulator.draw(Path(image_dir) / "network_after.png", "Network after the batch")
        after = row_counts(engine)
    except (RuntimeError, FileNotFoundError, ValueError, SQLAlchemyError) as error:
        print("Cannot run the pipeline:", error)
        return 1

    n = summary["n_windows"]
    detections, actions = after[0] - before[0], after[1] - before[1]
    print(f"Run {summary['run_id']} finished: {n} windows from the {summary['split']} split, "
          f"{summary['n_attack_windows']} attack windows")
    if summary["n_attack_windows"] < MIN_ATTACK_WINDOWS:
        print(f"WARNING: fewer than {MIN_ATTACK_WINDOWS} attack windows in the sample")
    print("Actions:", summary["actions"])
    print("Simulation:", summary["simulation"])
    print(f"Network drawings: {Path(image_dir) / 'network_before.png'} and network_after.png")
    print(f"detection_results: +{detections} rows (expected {2 * n}), total {after[0]}")
    print(f"response_actions:  +{actions} rows (expected {n}), total {after[1]}")
    if (detections, actions) == (2 * n, n):
        print("Row counts match.")
        return 0
    print("MISMATCH between the database and the processed windows.")
    return 3


if __name__ == "__main__":
    sys.exit(main())