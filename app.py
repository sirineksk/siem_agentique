"""Streamlit interface of the Agentic SIEM (Step 11). Run: streamlit run app.py"""
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

import config  # noqa: E402
from src.database import db  # noqa: E402

TABLES = ["datasets", "analysis_runs", "detection_results", "response_actions",
          "evaluation_metrics"]
IMAGES = [("Filter: Logistic Regression", "cm_logisticregression.png"),
          ("Filter: Naive Bayes", "cm_gaussiannb.png"),
          ("RNN", "rnn_confusion.png"),
          ("Response tree: 4 actions", "response_confusion.png"),
          ("Decision tree", "decision_tree.png")]


def connect():
    """Return the database engine, or None (with a friendly message) if it is not ready."""
    try:
        engine = db.get_engine()
        db.init_db(engine)
        return engine
    except (RuntimeError, SQLAlchemyError) as error:
        lines = str(error).splitlines()
        st.warning("The database is not ready. Check that PostgreSQL is running and that "
                   f"DATABASE_URL in .env is correct. ({lines[0] if lines else 'no details'})")
        return None


@st.cache_resource(show_spinner="Loading the test windows...")
def get_windows():
    """Scaled TEST windows, labels and windows meta (Step 5 files)."""
    from src.pipeline import load_windows
    return load_windows("test")


@st.cache_resource
def get_simulator():
    """The simulated network (one for the whole server)."""
    from src.simulation.network_sim import NetworkSimulator
    return NetworkSimulator()


@st.cache_resource(show_spinner="Loading the agents...")
def get_pipeline(db_key, _engine):
    """The pipeline with the trained agents (loaded once)."""
    from src.pipeline import SIEMPipeline
    return SIEMPipeline(engine=_engine, simulator=get_simulator())


def draw_png(title):
    """PNG bytes of the current network."""
    with tempfile.TemporaryDirectory() as folder:
        return get_simulator().draw(Path(folder) / "network.png", title).read_bytes()


def page_metrics():
    """Page 1: the saved evaluation results."""
    st.header("Metrics (TEST windows only)")
    path = config.REPORTS_DIR / "metrics.json"
    if not path.exists():
        st.info("reports/metrics.json not found. Run: python scripts/08_evaluate.py")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    st.caption(f"{data.get('n_windows')} test windows, {data.get('n_attack_windows')} "
               f"attack windows. {data.get('end_to_end_rule', '')}.")
    rows = [{"component": name, "level": r["level"], "accuracy": r["accuracy"],
             "precision": r["precision"], "recall": r["recall"], "f1": r["f1"]}
            for name, r in data["results"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.subheader("Recall per attack category")
    st.dataframe(pd.DataFrame(data["per_category_recall"]), hide_index=True)
    st.caption("recall: the window was detected (action other than ALLOW). "
               "correct_action_rate: the action matches ATTACK_ACTION_MAP. "
               "A category without windows in TEST has no value.")
    st.subheader("Confusion matrices and the decision tree")
    for title, name in IMAGES:
        image = config.REPORTS_DIR / name
        if image.exists():
            st.image(str(image), caption=title)


def pick_index(choice, window_id, y, meta):
    """Index of the window to run."""
    if choice.startswith("Random malicious"):
        return int(random.choice(np.flatnonzero(y == 1)))
    if choice.startswith("Random normal"):
        return int(random.choice(np.flatnonzero(y == 0)))
    matches = np.flatnonzero(meta["window_id"].to_numpy() == window_id)
    if len(matches) == 0:
        raise ValueError(f"window_id {window_id!r} is not in the test set")
    return int(matches[0])


def show_case(case):
    """Show the scores, features and decision of the last case."""
    result, decision = case["result"], case["result"]["decision"]
    st.subheader(f"Window {decision.window_id} (source {decision.srcip})")
    kind = "attack" if case["true_label"] else "normal"
    st.write(f"True label: {kind}. Attack category: {case['attack_cat']}.")
    left, right = st.columns(2)
    with left:
        st.markdown("**Filter: score of each flow**")
        st.bar_chart(pd.DataFrame({"score": result["filter"].details["flow_scores"]}))
        st.write(f"Window score {result['filter'].score:.4f}, label {result['filter'].label}")
    with right:
        st.markdown("**RNN**")
        st.metric("RNN score", f"{result['rnn'].score:.4f}")
        st.write(f"Label {result['rnn'].label}")
    st.markdown("**The five features of the decision tree**")
    st.dataframe(pd.DataFrame([result["features"]]), hide_index=True)
    status = (result["simulation"] or {}).get("status", "noop")
    st.markdown(f"### Decision: {decision.action}")
    st.write(decision.reason)
    st.write(f"Target host: {decision.target_host}. Simulation status: {status}.")


def page_run_case():
    """Page 2: run the pipeline on one window of the test set."""
    st.header("Run a case")
    engine = connect()
    if engine is None:
        return
    try:
        X, y, meta = get_windows()
        pipeline = get_pipeline(str(engine.url), engine)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        st.warning(f"The models or the data are not ready: {error}")
        return
    choice = st.radio("Window", ["Random malicious window", "Random normal window",
                                 "A window_id of the test set"], horizontal=True)
    window_id = ""
    if choice.startswith("A window_id"):
        window_id = st.text_input("window_id (for example w000123)").strip()
    if st.button("Run pipeline"):
        try:
            i = pick_index(choice, window_id, y, meta)
            before = draw_png("Before the action")
            result = pipeline.run_window(X[i], meta.iloc[i], true_label=y[i])
            db.finish_run(pipeline.run_id, "finished", engine=engine)
            after = draw_png("After the action")
        except (ValueError, RuntimeError, SQLAlchemyError) as error:
            st.error(f"The case failed: {error}")
        else:
            st.session_state["case"] = {
                "result": result, "true_label": int(y[i]), "before": before,
                "after": after, "attack_cat": str(meta.iloc[i]["attack_cat"])}
    if "case" in st.session_state:
        show_case(st.session_state["case"])


def page_simulation():
    """Page 3: the network before and after the last decision."""
    st.header("Network simulation")
    case = st.session_state.get("case")
    if case is None:
        st.info("No case yet. Run one in the page 'Run a case'. The network now:")
        st.image(draw_png("Current network"))
    else:
        left, right = st.columns(2)
        left.image(case["before"], caption="Before the action")
        right.image(case["after"], caption="After the action")
        details = (case["result"]["simulation"] or {}).get("details", "")
        if details:
            st.write(details)
    if st.button("Reset the network"):
        get_simulator().reset()
        st.session_state.pop("case", None)
        st.success("The network was reset. Open the page again to see it.")


def page_database():
    """Page 4: row counts and the last rows of the two result tables."""
    st.header("Database log")
    engine = connect()
    if engine is None:
        return
    st.subheader("Row counts")
    st.dataframe(pd.DataFrame([{t: db.count_rows(t, engine=engine) for t in TABLES}]),
                 hide_index=True)
    for table in ("detection_results", "response_actions"):
        st.subheader(f"Last 50 rows of {table}")
        rows = db.recent_rows(table, 50, engine=engine)
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        else:
            st.info("No rows yet.")


PAGES = {"Metrics": page_metrics, "Run a case": page_run_case,
         "Network simulation": page_simulation, "Database log": page_database}


def main():
    """Sidebar menu and the selected page."""
    st.set_page_config(page_title="Agentic SIEM", layout="wide")
    st.title("Agentic SIEM")
    PAGES[st.sidebar.radio("Page", list(PAGES))]()


main()