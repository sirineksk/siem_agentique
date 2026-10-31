"""Smoke tests of the Streamlit app (temporary SQLite database)."""
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import config
from src.database import db

APP = str(config.PROJECT_ROOT / "app.py")
MODELS_READY = (
    all((config.MODELS_DIR / name).exists() for name in
        ("rnn.keras", "rnn_meta.json", "filter_meta.json", "response_tree.joblib"))
    and (config.DATA_PROCESSED / "windows_test.npz").exists())


@pytest.fixture
def sqlite_url(tmp_path, monkeypatch):
    """Point the app to a temporary SQLite database."""
    url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    st.cache_resource.clear()
    return url


def open_page(page, timeout=60):
    """Start the app and open one page of the sidebar."""
    at = AppTest.from_file(APP, default_timeout=timeout).run()
    assert not at.exception
    at.sidebar.radio[0].set_value(page).run()
    return at


def test_metrics_page_shows_the_saved_tables(sqlite_url):
    at = open_page("Metrics")
    assert not at.exception
    assert len(at.dataframe) >= 2


def test_database_page_shows_counts_and_rows(sqlite_url):
    engine = db.get_engine(sqlite_url)
    db.init_db(engine)
    run_id = db.start_run("UNSW-NB15", 42, engine=engine)
    db.save_detection(run_id, "w000001", "rnn", 0.9, 1, 1, engine=engine)
    db.save_action(run_id, "w000001", "BLOCK_IP", srcip="1.2.3.4", engine=engine)
    at = open_page("Database log")
    assert not at.exception
    assert len(at.dataframe) == 3  # the counts and the two result tables
    assert at.dataframe[0].value.iloc[0]["detection_results"] == 1


def test_pages_are_friendly_without_a_database(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "")
    st.cache_resource.clear()
    for page in ("Database log", "Run a case"):
        at = open_page(page)
        assert not at.exception
        assert len(at.warning) == 1


def test_network_page_and_reset(sqlite_url):
    at = open_page("Network simulation")
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert len(at.success) == 1


@pytest.mark.skipif(not MODELS_READY, reason="needs the trained models and the test windows")
def test_run_a_malicious_case(sqlite_url):
    at = open_page("Run a case", timeout=180)
    at.button[0].click().run(timeout=180)
    assert not at.exception
    assert len(at.error) == 0
    case = at.session_state["case"]
    assert case["true_label"] == 1
    assert case["result"]["decision"].action in config.ACTIONS
    engine = db.get_engine(sqlite_url)
    assert db.count_rows("response_actions", engine=engine) == 1
    assert db.count_rows("detection_results", engine=engine) == 2