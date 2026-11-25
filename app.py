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
          ("Response tree", "response_confusion.png"),
          ("Decision tree", "decision_tree.png")]
MODEL_FILES = ("rnn.keras", "rnn_meta.json", "filter_meta.json", "response_tree.joblib")

# Same colours as the network drawing (src/simulation/network_sim.py)
ACTION_STYLE = {
    "ALLOW": {"color": "#2e9e4f", "icon": "🟢", "text": "Traffic looks normal. Nothing to do."},
    "ALERT": {"color": "#ff8c00", "icon": "🟠", "text": "Suspicious. An alert is raised."},
    "BLOCK_IP": {"color": "#d62728", "icon": "🔴", "text": "Hostile source. Its IP is blocked."},
    "ISOLATE_HOST": {"color": "#9e9e9e", "icon": "⚫", "text": "Target at risk. The host is isolated."},
}

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1280px;}
.hero {background: linear-gradient(120deg, #12213f 0%, #0d3b66 100%);
       border: 1px solid #1f3a63; border-radius: 18px; padding: 22px 28px; margin-bottom: 22px;}
.hero h1 {margin: 0; font-size: 2rem; color: #ffffff; letter-spacing: .01em;}
.hero p {margin: 4px 0 0; color: #a9bfdf; font-size: .98rem;}
.chip {display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: .78rem;
       margin: 12px 8px 0 0; border: 1px solid #2a4a78; color: #cfe0f7; background: #0d1a30;}
.chip.ok {border-color: #1f7a45; color: #8be0ae;}
.chip.bad {border-color: #8a3a3a; color: #ffb4b4;}
.step {border: 1px solid #1f3a63; border-radius: 14px; padding: 16px 18px;
       background: #0f1a2e; height: 100%;}
.step .t {font-size: .72rem; letter-spacing: .09em; text-transform: uppercase; color: #7f99bf;}
.step .v {font-size: 2.1rem; font-weight: 700; line-height: 1.15; margin: 4px 0 2px;}
.step .s {font-size: .85rem; color: #a9bfdf;}
.attack {color: #ff8f8f;}
.normal {color: #7fe0a3;}
.decision {border-radius: 16px; padding: 18px 26px; margin: 18px 0 10px; border: 1px solid;}
.decision .a {font-size: 1.7rem; font-weight: 800;}
.decision .d {font-size: .95rem; margin-top: 2px; color: #dbe6f6;}
.decision .r {font-size: .82rem; margin-top: 8px; color: #a9bfdf; font-family: monospace;}
.fact {border: 1px solid #1f3a63; border-radius: 12px; padding: 10px 14px; background: #0f1a2e;}
.fact .t {font-size: .7rem; letter-spacing: .08em; text-transform: uppercase; color: #7f99bf;}
.fact .v {font-size: 1.05rem; font-weight: 600; margin-top: 2px;}
.legend span {display: inline-block; margin-right: 18px; font-size: .88rem; color: #cfe0f7;}
.dot {display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 6px;}
[data-testid="stMetric"] {background: #0f1a2e; border: 1px solid #1f3a63; border-radius: 14px;
                          padding: 14px 18px;}
[data-testid="stSidebar"] {border-right: 1px solid #1f3a63;}
.brand {font-size: 1.25rem; font-weight: 800; color: #ffffff; margin-bottom: 2px;}
.brand-sub {font-size: .8rem; color: #7f99bf; margin-bottom: 18px;}
</style>
"""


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


def status_flags():
    """(models ready, windows ready, database ready) for the header chips. No message."""
    models = all((config.MODELS_DIR / name).exists() for name in MODEL_FILES)
    windows = (config.DATA_PROCESSED / "windows_test.npz").exists()
    try:
        with db.get_engine().connect():
            database = True
    except (RuntimeError, SQLAlchemyError):
        database = False
    return models, windows, database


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


def header():
    """Title band with the state of models, data and database."""
    models, windows, database = status_flags()
    chips = "".join(
        f'<span class="chip {"ok" if ok else "bad"}">{"●" if ok else "○"} {label}</span>'
        for label, ok in (("Models", models), ("Test windows", windows),
                          ("Database", database)))
    st.markdown(
        '<div class="hero"><h1>Agentic SIEM</h1>'
        "<p>Autonomous cyber-threat hunting on UNSW-NB15: filter, RNN and decision tree "
        f"agents, with a simulated network response.</p>{chips}</div>",
        unsafe_allow_html=True)


def percent(value):
    """A 0-1 value as a percentage text."""
    return "n/a" if value is None else f"{100 * value:.1f}%"


def page_metrics():
    """Page 1: the saved evaluation results."""
    st.subheader("Metrics")
    st.caption("TEST windows only, never used for training or for choosing thresholds.")
    path = config.REPORTS_DIR / "metrics.json"
    if not path.exists():
        st.info("reports/metrics.json not found. Run: python scripts/08_evaluate.py")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    results = data["results"]
    st.caption(f"{data.get('n_windows')} test windows, {data.get('n_attack_windows')} "
               f"attack windows. {data.get('end_to_end_rule', '')}.")

    system = results.get("End-to-end system")
    if system:
        st.markdown("##### End-to-end system")
        cols = st.columns(4)
        cols[0].metric("Precision", percent(system.get("precision")))
        cols[1].metric("Recall", percent(system.get("recall")))
        cols[2].metric("F1", f"{system.get('f1', 0):.3f}")
        cols[3].metric("False alarm rate", percent(system.get("false_alarm_rate")))

    st.markdown("##### Component comparison")
    rows = [{"component": name, "level": r["level"], "accuracy": r.get("accuracy"),
             "precision": r.get("precision"), "recall": r.get("recall"), "f1": r.get("f1")}
            for name, r in results.items()]
    table = pd.DataFrame(rows)
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            col: st.column_config.NumberColumn(col, format="%.3f")
            for col in ("accuracy", "precision", "recall", "f1")})
    with right:
        st.bar_chart(table.set_index("component")["f1"], horizontal=True)
        st.caption("F1 of each component. Never judge by accuracy alone: attacks are rare.")

    st.markdown("##### Recall per attack category")
    per_category = pd.DataFrame(data["per_category_recall"])
    st.dataframe(per_category, hide_index=True, width="stretch", column_config={
        "recall": st.column_config.ProgressColumn("recall", min_value=0, max_value=1,
                                                  format="%.2f"),
        "correct_action_rate": st.column_config.ProgressColumn(
            "correct_action_rate", min_value=0, max_value=1, format="%.2f")})
    st.caption("recall: the window was detected (action other than ALLOW). "
               "correct_action_rate: the action matches ATTACK_ACTION_MAP. "
               "A category without windows in TEST has no value.")

    available = [(title, config.REPORTS_DIR / name) for title, name in IMAGES
                 if (config.REPORTS_DIR / name).exists()]
    if available:
        st.markdown("##### Confusion matrices and the decision tree")
        for tab, (title, image) in zip(st.tabs([t for t, _ in available]), available):
            with tab:
                st.image(str(image), caption=title, width="stretch")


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


def step_card(title, score, label, note):
    """HTML card of one agent: its score, its verdict and a short note."""
    css, word = ("attack", "ATTACK") if label else ("normal", "NORMAL")
    return (f'<div class="step"><div class="t">{title}</div>'
            f'<div class="v">{score:.4f}</div>'
            f'<div class="s"><b class="{css}">{word}</b> &middot; {note}</div></div>')


def fact(title, value):
    """Small HTML box with a title and a value."""
    return f'<div class="fact"><div class="t">{title}</div><div class="v">{value}</div></div>'


def show_case(case):
    """Show the scores, features and decision of the last case."""
    result, decision = case["result"], case["result"]["decision"]
    filter_msg, rnn_msg = result["filter"], result["rnn"]
    style = ACTION_STYLE.get(decision.action, ACTION_STYLE["ALERT"])
    status = (result["simulation"] or {}).get("status", "noop")

    st.markdown(f"#### Window {decision.window_id}")
    detected = decision.action != "ALLOW"
    expected = config.ATTACK_ACTION_MAP.get(case["attack_cat"], "n/a")
    cols = st.columns(4)
    cols[0].markdown(fact("Source IP", decision.srcip), unsafe_allow_html=True)
    cols[1].markdown(fact("Ground truth", f"{'attack' if case['true_label'] else 'normal'}"
                                           f" ({case['attack_cat']})"), unsafe_allow_html=True)
    cols[2].markdown(fact("Detection", "correct ✔" if detected == bool(case["true_label"])
                          else "wrong ✘"), unsafe_allow_html=True)
    cols[3].markdown(fact("Expected action", expected), unsafe_allow_html=True)

    st.markdown("")
    left, middle, right = st.columns(3)
    n_flows = filter_msg.details.get("n_flows", 10)
    n_susp = filter_msg.details.get("n_suspicious")
    left.markdown(step_card("1 · Filter agent", filter_msg.score, filter_msg.label,
                            f"{n_susp}/{n_flows} suspicious flows" if n_susp is not None
                            else "score of the worst flow"), unsafe_allow_html=True)
    middle.markdown(step_card("2 · RNN agent", rnn_msg.score, rnn_msg.label,
                              "sequence of the 10 flows"), unsafe_allow_html=True)
    right.markdown(
        f'<div class="step"><div class="t">3 · Response agent</div>'
        f'<div class="v" style="color:{style["color"]}">{decision.action}</div>'
        f'<div class="s">decision tree on 5 features</div></div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="decision" style="border-color:{style["color"]};'
        f'background:{style["color"]}22">'
        f'<div class="a">{style["icon"]} {decision.action}</div>'
        f'<div class="d">{style["text"]} Target host: <b>{decision.target_host}</b>. '
        f'Simulation: <b>{status}</b>.</div>'
        f'<div class="r">{decision.reason}</div></div>', unsafe_allow_html=True)

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Filter: score of each flow**")
        st.bar_chart(pd.DataFrame({"score": filter_msg.details["flow_scores"]}),
                     y_label="attack score", x_label="flow in the window")
    with right:
        st.markdown("**The five features of the decision tree**")
        features = pd.DataFrame([result["features"]]).T.rename(columns={0: "value"})
        st.dataframe(features, width="stretch")
        st.caption("See the page 'Network simulation' for the network before and after.")


def page_run_case():
    """Page 2: run the pipeline on one window of the test set."""
    st.subheader("Run a case")
    engine = connect()
    if engine is None:
        return
    try:
        X, y, meta = get_windows()
        pipeline = get_pipeline(str(engine.url), engine)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        st.warning(f"The models or the data are not ready: {error}")
        return
    with st.container(border=True):
        pressed = st.button("Run pipeline", type="primary")
        choice = st.radio("Window", ["Random malicious window", "Random normal window",
                                     "A window_id of the test set"], horizontal=True)
        window_id = ""
        if choice.startswith("A window_id"):
            window_id = st.text_input("window_id (for example w000123)").strip()
    if pressed:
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
    else:
        st.info("Pick a kind of window and press 'Run pipeline' to see the three agents work.")


def page_simulation():
    """Page 3: the network before and after the last decision."""
    st.subheader("Network simulation")
    if st.button("Reset the network"):
        get_simulator().reset()
        st.session_state.pop("case", None)
        st.success("The network was reset.")
    case = st.session_state.get("case")
    if case is None:
        st.info("No case yet. Run one in the page 'Run a case'. The network now:")
        st.image(draw_png("Current network"), width="stretch")
    else:
        left, right = st.columns(2)
        left.image(case["before"], caption="Before the action", width="stretch")
        right.image(case["after"], caption="After the action", width="stretch")
        details = (case["result"]["simulation"] or {}).get("details", "")
        if details:
            st.info(details)
    state = get_simulator().state()
    isolated = [host for host, value in state["hosts"].items() if value == "isolated"]
    cols = st.columns(3)
    cols[0].metric("Blocked IPs", len(state["blocklist"]))
    cols[1].metric("Isolated hosts", len(isolated))
    cols[2].metric("Alerts raised", len(state["alerts"]))
    if state["blocklist"] or isolated:
        st.caption("Blocked: " + (", ".join(state["blocklist"]) or "none")
                   + ". Isolated: " + (", ".join(isolated) or "none") + ".")
    st.markdown(
        '<div class="legend"><span><i class="dot" style="background:#2e9e4f"></i>normal host</span>'
        '<span><i class="dot" style="background:#ff8c00"></i>alert</span>'
        '<span><i class="dot" style="background:#d62728"></i>blocked IP</span>'
        '<span><i class="dot" style="background:#9e9e9e"></i>isolated host</span></div>',
        unsafe_allow_html=True)


def page_database():
    """Page 4: row counts and the last rows of the two result tables."""
    st.subheader("Database log")
    engine = connect()
    if engine is None:
        return
    st.markdown("##### Row counts")
    st.dataframe(pd.DataFrame([{t: db.count_rows(t, engine=engine) for t in TABLES}]),
                 hide_index=True, width="stretch")
    actions = db.recent_rows("response_actions", 50, engine=engine)
    if actions:
        st.markdown("##### Actions among the last 50")
        counts = pd.Series([row["action_type"] for row in actions]).value_counts()
        st.bar_chart(counts.reindex([a for a in config.ACTIONS if a in counts.index]), height=240)
    for table in ("detection_results", "response_actions"):
        st.markdown(f"##### Last 50 rows of {table}")
        rows = actions if table == "response_actions" else db.recent_rows(
            table, 50, engine=engine)
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.info("No rows yet.")


PAGES = {"Metrics": page_metrics, "Run a case": page_run_case,
         "Network simulation": page_simulation, "Database log": page_database}


def main():
    """Sidebar menu and the selected page."""
    st.set_page_config(page_title="Agentic SIEM", page_icon="🛡️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.sidebar.markdown('<div class="brand">🛡️ Agentic SIEM</div>'
                        '<div class="brand-sub">Autonomous threat hunting</div>',
                        unsafe_allow_html=True)
    page = st.sidebar.radio("Page", list(PAGES))
    st.sidebar.caption("Dataset: UNSW-NB15. Windows of 10 flows per source IP.")
    header()
    PAGES[page]()


main()
