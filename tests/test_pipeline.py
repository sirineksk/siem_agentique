"""Tests for SIEMPipeline.run_window (mocked agents, temporary SQLite)."""
import numpy as np
import pandas as pd
import pytest
from sqlalchemy.orm import Session

from src.agents.messages import AgentMessage
from src.agents.response_agent import FEATURE_NAMES, ResponseAgent, train_tree
from src.database import db
from src.database.models import AnalysisRun, DetectionResult, ResponseAction
from src.pipeline import SIEMPipeline, sample_indices

# ASSUMPTION: FilterAgent.run(window_X, window_id) -> AgentMessage, like the RNN agent
# (Step 6 is not available yet). Only these fake agents depend on it.


class FakeFilter:
    """Fake filter agent: one fixed list of flow scores."""

    def __init__(self, scores):
        self.scores = scores

    def run(self, window_X, window_id):
        top = float(max(self.scores))
        details = {"flow_scores": list(self.scores),
                   "mean": float(np.mean(self.scores)), "max": top}
        return AgentMessage(window_id, "filter", top, int(top >= 0.5), details)


class FakeRNN:
    """Fake RNN agent: one fixed score."""

    def __init__(self, score):
        self.score = score

    def run(self, window_X, window_id):
        return AgentMessage(window_id, "rnn", self.score, int(self.score >= 0.5),
                            {"threshold": 0.5})


class NoDetailsFilter(FakeFilter):
    """Broken filter agent: the message has no mean/max."""

    def run(self, window_X, window_id):
        return AgentMessage(window_id, "filter", 0.9, 1, {})


class FailingRNN:
    """RNN agent that always fails."""

    def run(self, window_X, window_id):
        raise RuntimeError("boom")


HIGH = [0.8] * 9 + [0.97]
LOW = [0.05] * 9 + [0.1]
META = {"window_id": "w000001", "srcip": "175.45.176.2", "unique_dst_ips": 5,
        "unique_dst_ports": 8, "dstip_main": "149.171.126.10"}
LOW_META = {**META, "unique_dst_ips": 1, "unique_dst_ports": 1}
WINDOW = np.zeros((10, 4), dtype="float32")


@pytest.fixture
def engine(tmp_path):
    """A fresh SQLite database with the five tables."""
    eng = db.get_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    db.init_db(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def response_agent():
    """A small tree trained on fake data: low scores -> ALLOW, high -> ISOLATE_HOST."""
    rows = [[0.05, 0.1, 0.05, 1, 1]] * 10 + [[0.9, 0.97, 0.93, 5, 8]] * 10
    labels = ["ALLOW"] * 10 + ["ISOLATE_HOST"] * 10
    return ResponseAgent(train_tree(pd.DataFrame(rows, columns=FEATURE_NAMES), labels))


def make_pipeline(engine, response_agent, scores=HIGH, rnn=0.93, filter_cls=FakeFilter,
                  rnn_agent=None):
    """Build a pipeline with fake agents."""
    return SIEMPipeline(filter_agent=filter_cls(scores),
                        rnn_agent=rnn_agent or FakeRNN(rnn),
                        response_agent=response_agent, engine=engine)


def counts(engine):
    """Rows in detection_results and response_actions."""
    return (db.count_rows("detection_results", engine=engine),
            db.count_rows("response_actions", engine=engine))


def test_high_scores_give_isolate_host(engine, response_agent):
    result = make_pipeline(engine, response_agent).run_window(WINDOW, META)
    assert result["decision"].action == "ISOLATE_HOST"
    assert result["decision"].target_host == "149.171.126.10"
    assert result["decision"].srcip == "175.45.176.2"
    assert result["simulation"] is None
    assert set(result) == {"filter", "rnn", "features", "decision", "simulation"}


def test_low_scores_give_allow(engine, response_agent):
    pipeline = make_pipeline(engine, response_agent, scores=LOW, rnn=0.05)
    assert pipeline.run_window(WINDOW, LOW_META)["decision"].action == "ALLOW"


def test_features_come_from_agents_and_meta(engine, response_agent):
    pipeline = make_pipeline(engine, response_agent, scores=[0.2, 0.4], rnn=0.6)
    features = pipeline.run_window(WINDOW, {**META, "unique_dst_ips": 3,
                                            "unique_dst_ports": 7})["features"]
    assert list(features) == FEATURE_NAMES
    expected = [0.3, 0.4, 0.6, 3, 7]
    assert features.values() == pytest.approx(expected) or \
        list(features.values()) == pytest.approx(expected)


def test_rows_saved_for_one_window(engine, response_agent):
    pipeline = make_pipeline(engine, response_agent)
    pipeline.run_window(WINDOW, META, true_label=1)
    assert counts(engine) == (2, 1)
    with Session(engine) as session:
        detections = session.query(DetectionResult).order_by(DetectionResult.id).all()
        action = session.query(ResponseAction).one()
    assert [d.agent_name for d in detections] == ["filter", "rnn"]
    assert all(d.run_id == pipeline.run_id and d.true_label == 1 for d in detections)
    assert action.action_type == "ISOLATE_HOST"
    assert action.simulation_status == "noop"
    assert action.window_id == "w000001"


def test_true_label_is_optional(engine, response_agent):
    make_pipeline(engine, response_agent).run_window(WINDOW, META)
    with Session(engine) as session:
        assert all(d.true_label is None for d in session.query(DetectionResult).all())


def test_invalid_filter_message_saves_nothing(engine, response_agent):
    pipeline = make_pipeline(engine, response_agent, filter_cls=NoDetailsFilter)
    with pytest.raises(ValueError):
        pipeline.run_window(WINDOW, META)
    assert counts(engine) == (0, 0)


def test_agent_failure_saves_nothing(engine, response_agent):
    pipeline = make_pipeline(engine, response_agent, rnn_agent=FailingRNN())
    with pytest.raises(RuntimeError):
        pipeline.run_window(WINDOW, META)
    assert counts(engine) == (0, 0)


def test_bad_window_shape_is_rejected(engine, response_agent):
    pipeline = make_pipeline(engine, response_agent)
    with pytest.raises(ValueError):
        pipeline.run_window(np.zeros((5, 4)), META)
    assert counts(engine) == (0, 0)


def test_missing_meta_key_is_rejected(engine, response_agent):
    pipeline = make_pipeline(engine, response_agent)
    bad_meta = {k: v for k, v in META.items() if k != "dstip_main"}
    with pytest.raises(ValueError):
        pipeline.run_window(WINDOW, bad_meta)
    assert counts(engine) == (0, 0)


class BadSimulator:
    """Broken simulator: returns an unknown status."""

    def apply(self, action, srcip, dstip):
        return {"status": "weird", "details": ""}


def make_sim_pipeline(engine, response_agent, simulator, scores=HIGH, rnn=0.93):
    """Pipeline with fake agents and a simulator."""
    return SIEMPipeline(filter_agent=FakeFilter(scores), rnn_agent=FakeRNN(rnn),
                        response_agent=response_agent, simulator=simulator, engine=engine)


def test_simulator_applies_the_decision_and_status_is_saved(engine, response_agent):
    from src.simulation.network_sim import NetworkSimulator
    sim = NetworkSimulator()
    result = make_sim_pipeline(engine, response_agent, sim).run_window(WINDOW, META)
    host = sim.map_target(META["dstip_main"])
    assert result["decision"].action == "ISOLATE_HOST"
    assert result["simulation"]["status"] == "applied"
    assert sim.state()["hosts"][host] == "isolated"
    with Session(engine) as session:
        assert session.query(ResponseAction).one().simulation_status == "applied"


def test_repeated_action_on_the_same_host_is_noop(engine, response_agent):
    from src.simulation.network_sim import NetworkSimulator
    pipeline = make_sim_pipeline(engine, response_agent, NetworkSimulator())
    pipeline.run_window(WINDOW, META)
    pipeline.run_window(WINDOW, {**META, "window_id": "w000002"})
    with Session(engine) as session:
        statuses = [a.simulation_status for a in
                    session.query(ResponseAction).order_by(ResponseAction.id)]
    assert statuses == ["applied", "noop"]


def test_allow_leaves_the_network_unchanged(engine, response_agent):
    from src.simulation.network_sim import NetworkSimulator
    sim = NetworkSimulator()
    before = sim.state()
    pipeline = make_sim_pipeline(engine, response_agent, sim, scores=LOW, rnn=0.05)
    result = pipeline.run_window(WINDOW, LOW_META)
    assert result["decision"].action == "ALLOW"
    assert result["simulation"]["status"] == "noop"
    assert sim.state() == before


def test_unknown_simulation_status_saves_nothing(engine, response_agent):
    pipeline = make_sim_pipeline(engine, response_agent, BadSimulator())
    with pytest.raises(ValueError):
        pipeline.run_window(WINDOW, META)
    assert counts(engine) == (0, 0)


def test_batch_counts_simulation_statuses(engine, response_agent, tmp_path):
    from src.simulation.network_sim import NetworkSimulator
    write_split(tmp_path, 40, attack_idx=range(0, 40, 4))
    pipeline = make_sim_pipeline(engine, response_agent, NetworkSimulator())
    summary = pipeline.run_batch(n=20, data_dir=tmp_path)
    # every window isolates the same host: the first changes the network, the others do not
    assert summary["simulation"] == {"applied": 1, "noop": 19}


def test_batch_without_simulator_counts_noop(engine, response_agent, tmp_path):
    write_split(tmp_path, 40, attack_idx=range(0, 40, 4))
    summary = make_pipeline(engine, response_agent).run_batch(n=20, data_dir=tmp_path)
    assert summary["simulation"] == {"applied": 0, "noop": 20}


def write_split(folder, n_windows=40, attack_idx=()):
    """Write fake windows_test.npz and windows_meta_test.parquet."""
    y = np.zeros(n_windows, dtype="int8")
    y[list(attack_idx)] = 1
    ids = np.array([f"w{i:06d}" for i in range(1, n_windows + 1)])
    np.savez(folder / "windows_test.npz", X=np.zeros((n_windows, 10, 4), dtype="float32"),
             y=y, y_flows=np.zeros((n_windows, 10), dtype="int8"), window_ids=ids)
    pd.DataFrame({"window_id": ids, "srcip": "175.45.176.2",
                  "attack_cat": np.where(y == 1, "DoS", "Normal"),
                  "unique_dst_ips": 5, "unique_dst_ports": 8,
                  "dstip_main": "149.171.126.10"}).to_parquet(
        folder / "windows_meta_test.parquet", index=False)


def run_status(engine, run_id):
    """Status of a run in the database."""
    with Session(engine) as session:
        return session.get(AnalysisRun, run_id).status


def test_batch_processes_windows_and_matches_database(engine, response_agent, tmp_path):
    write_split(tmp_path, 40, attack_idx=range(0, 40, 4))  # 10 attack windows
    pipeline = make_pipeline(engine, response_agent)
    summary = pipeline.run_batch(n=20, data_dir=tmp_path)
    assert summary["n_windows"] == 20
    assert summary["n_attack_windows"] >= 10
    assert sum(summary["actions"].values()) == 20
    assert summary["actions"]["ISOLATE_HOST"] == 20
    assert counts(engine) == (40, 20)
    assert run_status(engine, pipeline.run_id) == "finished"
    with Session(engine) as session:
        stored = session.query(DetectionResult).filter(DetectionResult.true_label == 1).count()
    assert stored == 2 * summary["n_attack_windows"]


def test_sample_has_at_least_ten_attacks():
    y = np.zeros(200, dtype="int8")
    y[:12] = 1
    for seed in (1, 42, 99):
        picked = sample_indices(y, 30, seed)
        assert len(picked) == len(set(picked.tolist())) == 30
        assert y[picked].sum() >= 10


def test_sample_with_few_attacks_takes_them_all():
    y = np.zeros(100, dtype="int8")
    y[[3, 50, 77]] = 1
    assert {3, 50, 77} <= set(sample_indices(y, 20, 42).tolist())


def test_sample_is_reproducible():
    y = np.zeros(200, dtype="int8")
    y[:15] = 1
    assert np.array_equal(sample_indices(y, 30, 42), sample_indices(y, 30, 42))


def test_batch_larger_than_split_fails(engine, response_agent, tmp_path):
    write_split(tmp_path, 40)
    pipeline = make_pipeline(engine, response_agent)
    with pytest.raises(ValueError):
        pipeline.run_batch(n=100, data_dir=tmp_path)
    assert run_status(engine, pipeline.run_id) == "failed"
    assert counts(engine) == (0, 0)


def test_agent_failure_marks_run_failed(engine, response_agent, tmp_path):
    write_split(tmp_path, 40, attack_idx=range(10))
    pipeline = make_pipeline(engine, response_agent, rnn_agent=FailingRNN())
    with pytest.raises(RuntimeError):
        pipeline.run_batch(n=5, data_dir=tmp_path)
    assert run_status(engine, pipeline.run_id) == "failed"
    assert counts(engine) == (0, 0)


def test_batch_twice_is_rejected(engine, response_agent, tmp_path):
    write_split(tmp_path, 40, attack_idx=range(10))
    pipeline = make_pipeline(engine, response_agent)
    pipeline.run_batch(n=5, data_dir=tmp_path)
    with pytest.raises(RuntimeError):
        pipeline.run_batch(n=5, data_dir=tmp_path)


def test_missing_files_mark_run_failed(engine, response_agent, tmp_path):
    pipeline = make_pipeline(engine, response_agent)
    with pytest.raises(FileNotFoundError):
        pipeline.run_batch(n=5, data_dir=tmp_path)
    assert run_status(engine, pipeline.run_id) == "failed"


def test_mismatched_meta_is_rejected(engine, response_agent, tmp_path):
    write_split(tmp_path, 40)
    path = tmp_path / "windows_meta_test.parquet"
    meta = pd.read_parquet(path)
    meta["window_id"] = meta["window_id"].iloc[::-1].to_numpy()
    meta.to_parquet(path, index=False)
    pipeline = make_pipeline(engine, response_agent)
    with pytest.raises(ValueError):
        pipeline.run_batch(n=5, data_dir=tmp_path)
    assert counts(engine) == (0, 0)