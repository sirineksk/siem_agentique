"""Database access: engine, table creation and logging functions."""
import argparse
import os
from datetime import datetime
from functools import lru_cache

from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine, func, inspect, select
from sqlalchemy.orm import Session

from config import PROJECT_ROOT
from src.database.models import (
    AnalysisRun,
    Base,
    Dataset,
    DetectionResult,
    EvaluationMetric,
    ResponseAction,
)

VALID_STATUSES = ("running", "finished", "failed")


@lru_cache(maxsize=None)
def _make_engine(url: str) -> Engine:
    """Create (once per URL) the SQLAlchemy engine."""
    return create_engine(url)


def get_engine(url: str | None = None) -> Engine:
    """Return the engine. Without a url, DATABASE_URL is read from .env."""
    if url is None:
        load_dotenv(PROJECT_ROOT / ".env")
        url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set. Copy .env.example to .env and fill it in.")
    return _make_engine(url)


def init_db(engine: Engine | None = None) -> Engine:
    """Create the five tables if they do not exist yet."""
    if engine is None:
        engine = get_engine()
    Base.metadata.create_all(engine)
    return engine


def start_run(dataset_name: str, seed: int, engine: Engine | None = None,
              version: str | None = None, source: str | None = None,
              notes: str | None = None) -> int:
    """Create a run with status 'running' and return its id.

    The dataset is reused if one with the same name exists, else created.
    """
    if engine is None:
        engine = get_engine()
    with Session(engine) as session:
        dataset = session.scalar(select(Dataset).where(Dataset.name == dataset_name))
        if dataset is None:
            dataset = Dataset(name=dataset_name, version=version, source=source)
            session.add(dataset)
            session.flush()
        run = AnalysisRun(dataset_id=dataset.id, status="running",
                          random_seed=seed, notes=notes)
        session.add(run)
        session.flush()
        run_id = run.id
        session.commit()
    return run_id


def finish_run(run_id: int, status: str, engine: Engine | None = None) -> None:
    """Set the final status (finished/failed) and the finish time of a run."""
    if status not in VALID_STATUSES:
        raise ValueError(f"status must be one of {VALID_STATUSES}, got {status!r}")
    if engine is None:
        engine = get_engine()
    with Session(engine) as session:
        run = session.get(AnalysisRun, run_id)
        if run is None:
            raise ValueError(f"Run {run_id} does not exist")
        run.status = status
        run.finished_at = datetime.now()
        session.commit()


def _insert(engine: Engine | None, row) -> int:
    """Insert one row and return its id."""
    if engine is None:
        engine = get_engine()
    with Session(engine) as session:
        session.add(row)
        session.flush()
        row_id = row.id
        session.commit()
    return row_id


def save_detection(run_id: int, window_id: str, agent_name: str, score: float,
                   predicted_label: int, true_label: int | None = None,
                   engine: Engine | None = None) -> int:
    """Log the score of one agent (filter/rnn) for one window."""
    return _insert(engine, DetectionResult(
        run_id=run_id, window_id=window_id, agent_name=agent_name, score=score,
        predicted_label=predicted_label, true_label=true_label))


def save_action(run_id: int, window_id: str, action_type: str,
                srcip: str | None = None, target_host: str | None = None,
                reason: str | None = None, simulation_status: str | None = None,
                engine: Engine | None = None) -> int:
    """Log the action chosen by the response agent for one window."""
    return _insert(engine, ResponseAction(
        run_id=run_id, window_id=window_id, srcip=srcip, target_host=target_host,
        action_type=action_type, reason=reason, simulation_status=simulation_status))


def save_metric(run_id: int, model_name: str, split: str,
                accuracy: float | None = None, precision_score: float | None = None,
                recall_score: float | None = None, f1_score: float | None = None,
                engine: Engine | None = None) -> int:
    """Log the evaluation metrics of one model on one split."""
    return _insert(engine, EvaluationMetric(
        run_id=run_id, model_name=model_name, split=split, accuracy=accuracy,
        precision_score=precision_score, recall_score=recall_score, f1_score=f1_score))


def count_rows(table: str, engine: Engine | None = None) -> int:
    """Return the number of rows in one of the five tables."""
    if table not in Base.metadata.tables:
        raise ValueError(f"Unknown table {table!r}. Known: {sorted(Base.metadata.tables)}")
    if engine is None:
        engine = get_engine()
    with Session(engine) as session:
        return session.scalar(select(func.count()).select_from(Base.metadata.tables[table]))


def recent_rows(table: str, limit: int = 50, engine: Engine | None = None) -> list[dict]:
    """Return the last `limit` rows of one of the five tables (newest first) as dictionaries."""
    if table not in Base.metadata.tables:
        raise ValueError(f"Unknown table {table!r}. Known: {sorted(Base.metadata.tables)}")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if engine is None:
        engine = get_engine()
    tbl = Base.metadata.tables[table]
    with Session(engine) as session:
        rows = session.execute(
            select(tbl).order_by(tbl.c.id.desc()).limit(limit)).mappings().all()
    return [dict(row) for row in rows]


def main() -> None:
    """Command line: python -m src.database.db --init"""
    parser = argparse.ArgumentParser(description="Database utilities.")
    parser.add_argument("--init", action="store_true", help="create the five tables")
    args = parser.parse_args()
    if args.init:
        engine = init_db()
        print("Database:", engine.url.render_as_string(hide_password=True))
        print("Tables:", sorted(inspect(engine).get_table_names()))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()