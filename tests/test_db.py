"""Tests for the database layer (temporary SQLite file, no PostgreSQL needed)."""
import pytest
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from src.database import db
from src.database.models import AnalysisRun, DetectionResult

TABLES = ["analysis_runs", "datasets", "detection_results",
          "evaluation_metrics", "response_actions"]


@pytest.fixture
def engine(tmp_path):
    """A fresh SQLite database with the five tables."""
    eng = db.get_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    db.init_db(eng)
    yield eng
    eng.dispose()


def test_init_creates_five_tables(engine):
    assert sorted(inspect(engine).get_table_names()) == TABLES


def test_one_row_in_each_table(engine):
    run_id = db.start_run("UNSW-NB15", 42, engine=engine)
    db.save_detection(run_id, "w000001", "rnn", 0.93, 1, true_label=1, engine=engine)
    db.save_action(run_id, "w000001", "ISOLATE_HOST", srcip="175.45.176.2",
                   target_host="Web-Server", reason="high scores",
                   simulation_status="applied", engine=engine)
    db.save_metric(run_id, "rnn", "test", accuracy=0.9, precision_score=0.8,
                   recall_score=0.7, f1_score=0.75, engine=engine)
    for table in TABLES:
        assert db.count_rows(table, engine=engine) == 1

    with Session(engine) as session:
        detection = session.query(DetectionResult).one()
        assert detection.run_id == run_id
        assert detection.agent_name == "rnn"
        assert detection.score == pytest.approx(0.93)


def test_start_run_reuses_dataset(engine):
    db.start_run("UNSW-NB15", 42, engine=engine)
    db.start_run("UNSW-NB15", 42, engine=engine)
    assert db.count_rows("datasets", engine=engine) == 1
    assert db.count_rows("analysis_runs", engine=engine) == 2


def test_finish_run(engine):
    run_id = db.start_run("UNSW-NB15", 42, engine=engine)
    with Session(engine) as session:
        assert session.get(AnalysisRun, run_id).status == "running"
    db.finish_run(run_id, "finished", engine=engine)
    with Session(engine) as session:
        run = session.get(AnalysisRun, run_id)
        assert run.status == "finished"
        assert run.finished_at is not None
    with pytest.raises(ValueError):
        db.finish_run(run_id, "done", engine=engine)


def test_count_rows_unknown_table(engine):
    with pytest.raises(ValueError):
        db.count_rows("users", engine=engine)


def test_recent_rows_newest_first_and_limited(engine):
    run_id = db.start_run("UNSW-NB15", 42, engine=engine)
    for i in range(5):
        db.save_detection(run_id, f"w{i}", "rnn", 0.5, 0, engine=engine)
    rows = db.recent_rows("detection_results", limit=3, engine=engine)
    assert [r["window_id"] for r in rows] == ["w4", "w3", "w2"]
    assert rows[0]["run_id"] == run_id


def test_recent_rows_rejects_bad_input(engine):
    with pytest.raises(ValueError):
        db.recent_rows("users", engine=engine)
    with pytest.raises(ValueError):
        db.recent_rows("datasets", limit=0, engine=engine)