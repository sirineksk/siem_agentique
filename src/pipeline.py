"""SIEMPipeline: runs the three agents on windows and logs the results."""
from pathlib import Path

import numpy as np
import pandas as pd

from config import ACTIONS, DATA_PROCESSED, SEED, WINDOW_SIZE
from src.agents.response_agent import ResponseAgent, window_features
from src.database import db

DATASET_NAME = "UNSW-NB15"
META_KEYS = ("window_id", "srcip", "unique_dst_ips", "unique_dst_ports", "dstip_main")
MIN_ATTACK_WINDOWS = 10  # the batch sample holds at least this many attack windows


def load_windows(split, data_dir=None):
    """Load windows_{split}.npz and windows_meta_{split}.parquet (Step 5 outputs).

    Returns (X, y, meta). Raises if a file is missing or if the two files
    do not describe the same windows in the same order.
    """
    folder = Path(data_dir) if data_dir else DATA_PROCESSED
    npz_path = folder / f"windows_{split}.npz"
    meta_path = folder / f"windows_meta_{split}.parquet"
    for path in (npz_path, meta_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run scripts/03_make_windows.py first.")
    with np.load(npz_path) as data:
        X, y, window_ids = data["X"], data["y"], data["window_ids"]
    meta = pd.read_parquet(meta_path)
    if not len(X) == len(y) == len(meta) or \
            window_ids.astype(str).tolist() != meta["window_id"].astype(str).tolist():
        raise ValueError("windows_*.npz and windows_meta_*.parquet do not match")
    return X, y, meta


def sample_indices(y, n, seed=SEED, min_attacks=MIN_ATTACK_WINDOWS):
    """Pick n random windows, including at least min_attacks attack windows if available."""
    y = np.asarray(y)
    if n < 1:
        raise ValueError("n must be at least 1")
    if n > len(y):
        raise ValueError(f"n={n} but the split has only {len(y)} windows")
    rng = np.random.default_rng(seed)
    attacks = np.flatnonzero(y == 1)
    n_attack = min(min_attacks, len(attacks), n)
    chosen = (rng.choice(attacks, size=n_attack, replace=False) if n_attack
              else np.array([], dtype=np.int64))
    rest = np.setdiff1d(np.arange(len(y)), chosen)
    extra = rng.choice(rest, size=n - n_attack, replace=False)
    indices = np.concatenate([chosen, extra])
    rng.shuffle(indices)
    return indices


def _load_filter_agent():
    """Load the trained Filter agent (Step 6)."""
    try:
        from src.agents.filter_agent import FilterAgent
    except ImportError as error:
        raise RuntimeError("FilterAgent is not available yet (Step 6).") from error
    return FilterAgent()


def _load_rnn_agent():
    """Load the trained RNN agent (Step 7)."""
    try:
        from src.agents.rnn_agent import RNNAgent
    except ImportError as error:
        raise RuntimeError("RNNAgent is not available yet (Step 7).") from error
    return RNNAgent()


class SIEMPipeline:
    """Runs Filter, RNN and Response agents on windows and logs to the database."""

    def __init__(self, filter_agent=None, rnn_agent=None, response_agent=None,
                 simulator=None, engine=None, dataset_name=DATASET_NAME, seed=SEED):
        """Load the agents (if not given) and start a database run."""
        self.simulator = simulator  # None, or an object with apply(action, srcip, dstip)
        self.filter_agent = filter_agent if filter_agent is not None else _load_filter_agent()
        self.rnn_agent = rnn_agent if rnn_agent is not None else _load_rnn_agent()
        self.response_agent = (response_agent if response_agent is not None
                               else ResponseAgent.load())
        self.engine = engine if engine is not None else db.get_engine()
        self.run_id = db.start_run(dataset_name, seed, engine=self.engine)
        self._closed = False

    def run_window(self, X_window, meta_row, true_label=None) -> dict:
        """Process one window and log 2 detections and 1 action.

        X_window: scaled window of shape (WINDOW_SIZE, n_features).
        meta_row: dict or Series with window_id, srcip, unique_dst_ips,
                  unique_dst_ports and dstip_main.
        Nothing is written to the database if any step fails.
        """
        window = np.asarray(X_window)
        if window.ndim != 2 or window.shape[0] != WINDOW_SIZE:
            raise ValueError(f"X_window must have shape ({WINDOW_SIZE}, n_features), "
                             f"got {window.shape}")
        missing = [key for key in META_KEYS if key not in meta_row]
        if missing:
            raise ValueError(f"meta_row lacks: {missing}")
        window_id = str(meta_row["window_id"])

        filter_msg = self.filter_agent.run(window, window_id)
        rnn_msg = self.rnn_agent.run(window, window_id)
        if filter_msg.agent != "filter" or rnn_msg.agent != "rnn":
            raise ValueError("Unexpected agent names in the agent messages")
        for key in ("mean", "max"):
            if key not in filter_msg.details:
                raise ValueError(f"The filter message has no details['{key}']")

        features = window_features(filter_msg.details["mean"], filter_msg.details["max"],
                                   rnn_msg.score, meta_row["unique_dst_ips"],
                                   meta_row["unique_dst_ports"])
        decision = self.response_agent.run(features, window_id, str(meta_row["srcip"]),
                                           str(meta_row["dstip_main"]))
        simulation = None
        simulation_status = "noop"
        if self.simulator is not None:
            simulation = self.simulator.apply(decision.action, decision.srcip,
                                              meta_row["dstip_main"])
            simulation_status = simulation.get("status")
            if simulation_status not in ("applied", "noop"):
                raise ValueError(f"Unexpected simulation status: {simulation_status!r}")

        label = None if true_label is None else int(true_label)
        for msg in (filter_msg, rnn_msg):
            db.save_detection(self.run_id, window_id, msg.agent, float(msg.score),
                              int(msg.label), label, engine=self.engine)
        db.save_action(self.run_id, window_id, decision.action, srcip=decision.srcip,
                       target_host=decision.target_host, reason=decision.reason,
                       simulation_status=simulation_status, engine=self.engine)
        return {"filter": filter_msg, "rnn": rnn_msg, "features": features,
                "decision": decision, "simulation": simulation}

    def run_batch(self, split="test", n=100, seed=SEED, data_dir=None) -> dict:
        """Process n random windows of a split, then close the database run.

        The sample holds at least MIN_ATTACK_WINDOWS attack windows if the split
        has that many. If anything fails, the run is marked 'failed' and the
        error is raised (rows already saved stay in the database).
        One pipeline object is one run: it can process one batch only.
        """
        if self._closed:
            raise RuntimeError("This run is already closed: create a new SIEMPipeline.")
        try:
            X, y, meta = load_windows(split, data_dir)
            indices = sample_indices(y, n, seed)
            actions = dict.fromkeys(ACTIONS, 0)
            simulation = {"applied": 0, "noop": 0}
            for i in indices:
                result = self.run_window(X[i], meta.iloc[i], true_label=y[i])
                actions[result["decision"].action] += 1
                status = result["simulation"]["status"] if result["simulation"] else "noop"
                simulation[status] += 1
        except Exception:
            self._close("failed")
            raise
        self._close("finished")
        return {"run_id": self.run_id, "split": split, "n_windows": len(indices),
                "n_attack_windows": int(y[indices].sum()), "actions": actions,
                "simulation": simulation}

    def _close(self, status):
        """Set the final status of the database run."""
        db.finish_run(self.run_id, status, engine=self.engine)
        self._closed = True