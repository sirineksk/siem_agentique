# Agentic SIEM

Autonomous cyber-threat hunting on the UNSW-NB15 network-intrusion data set.
Three agents work in sequence on windows of 10 consecutive network flows of the
same source address:

1. **Filter agent**: Logistic Regression and Naive Bayes score every flow; the
   window gets the highest flow score.
2. **RNN agent**: a SimpleRNN scores the whole window.
3. **Response agent**: a decision tree picks one action (ALLOW, ALERT, BLOCK_IP or
   ISOLATE_HOST) from five features (filter mean and max, RNN score, number of
   distinct destination addresses and ports).

Every score and action is logged in PostgreSQL (five tables), the action is applied
on a simulated network of 10 hosts, and a Streamlit interface shows everything.

## Requirements

- Windows with Python 3.11 (`py -3.11`), PostgreSQL 15 or later, no GPU needed.
- The two data files (see "Data").

## Installation

    py -3.11 -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

In PowerShell the activation command is `.venv\Scripts\Activate.ps1`.

## Data

Put these two files in `data/raw/` (they are not pushed to Git):

- `UNSW-NB15_1.csv` (about 169 MB, 700,001 records, no header line)
- `NUSW-NB15_features.csv` (the column names)

They belong to the UNSW-NB15 data set (UNSW Canberra Cyber Range).

## Database

Create the database `siem_db`, copy `.env.example` to `.env` and write your
PostgreSQL password in it. The complete steps are in `docs/db_setup.md`.

## Run everything (from the project root, in this order)

    python scripts/01_inspect_data.py
    python scripts/02_preprocess.py
    python scripts/03_make_windows.py
    python scripts/04_train_filter.py
    python scripts/05_train_rnn.py
    python -m src.database.db --init
    python scripts/06_train_response.py
    python scripts/07_run_pipeline_demo.py
    python scripts/08_evaluate.py
    streamlit run app.py

| Script | What it does | Main outputs |
|---|---|---|
| 01 | Inspects the raw data (nothing is modified) | `reports/data_inspection.md` |
| 02 | Cleans the data, one-hot encodes proto, state and service | `data/processed/flows.parquet`, `models/feature_columns.json` (71 features), `models/categories.json` |
| 03 | Builds the windows, splits them 60/20/20, scales with a scaler fitted on train | `data/processed/windows_{train,val,test}.npz`, `windows_meta_*.parquet`, `models/scaler.joblib` |
| 04 | Trains the filter on flows; thresholds chosen on validation | `models/filter_*.joblib`, `models/filter_meta.json`, `reports/filter_comparison.csv` |
| 05 | Trains the RNN (`--cell simple|lstm|gru`, `--epochs N`) | `models/rnn.keras`, `models/rnn_meta.json`, `reports/rnn_*.png` |
| 06 | Computes the five features with the trained agents, trains the tree on validation, tests once | `models/response_tree.joblib`, `reports/response_metrics.json`, `reports/decision_tree.png` |
| 07 | Runs the pipeline on 100 test windows (at least 10 attacks), applies the actions on the simulated network, checks the database row counts | rows in PostgreSQL, `reports/network_before.png`, `reports/network_after.png` |
| 08 | Final evaluation on the test windows only (`--no-db` skips the database) | `reports/metrics.json`, `reports/per_category_recall.csv`, rows in `evaluation_metrics` |

Scripts 06 and 07 also accept `--demo` (fake data in a temporary folder, for a
quick check without the trained models). Scripts 04 to 06 print their metrics;
script 07 must end with "Row counts match."

Expected numbers after the full run (test split; they can differ slightly from
one machine to another):

| Component | Level | Precision | Recall | F1 |
|---|---|---|---|---|
| Filter, Logistic Regression | flow | 0.873 | 0.963 | 0.916 |
| Filter, Naive Bayes | flow | 0.587 | 0.996 | 0.739 |
| RNN | window | 0.964 | 0.998 | 0.981 |
| Decision tree (4 actions, macro) | window | 0.736 | 0.746 | 0.741 |
| Whole system (action other than ALLOW) | window | 0.974 | 0.998 | 0.986 |

Data after cleaning: 700,001 flows, 69,983 windows (41,989 train, 13,997
validation, 13,997 test, of which 531 test windows are attacks).

## Interface

`streamlit run app.py` opens four pages: Metrics, Run a case (one window through
the three agents), Network simulation (before and after the action, with a reset
button) and Database log (row counts and the last 50 rows). The first time,
Streamlit asks for an optional e-mail address: press Enter.

## Tests

    pytest

All tests must pass. The tests use fake agents and temporary SQLite databases, so
they do not touch PostgreSQL. Two of them (the training script and one app test)
need the files produced by the scripts and are skipped or self-contained when
those files are missing.

## Limitations

- Only the first file of the data set is used (700,001 of about 2.5 million records,
  40 source addresses).
- The windows are split at random, not by source address, so the results can be
  optimistic.
- Shellcode and Worms have no window in the test split, and Backdoors (3),
  Analysis (9) and DoS (14) have very few: their numbers are not reliable.
- The expected action of a window comes from an assumption (`ATTACK_ACTION_MAP`
  in `config.py`), not from labelled data.
- The filter is evaluated per flow, the other components per window.
- The scores separate attacks from normal traffic much better than attack types
  from each other, so the tree is weak at choosing the action (macro-F1 0.74)
  while the detection is excellent (recall 0.998, 14 false alarms out of 13,466
  normal windows).
- The simulation is a simplified model, not a real firewall.

## Troubleshooting

| Message | Cause and fix |
|---|---|
| `No suitable Python runtime found` for `py -3.11` | Python 3.11 is not installed: install it from python.org |
| `running scripts is disabled` in PowerShell | Use CMD, or `.venv\Scripts\activate` in CMD |
| `FileNotFoundError ... windows_*.npz` | Run script 03 first (and 02 before it) |
| `RNN model not found` or `filter_meta.json not found` | Run scripts 05 and 04 first |
| `password authentication failed` | Wrong password in `.env` |
| `connection refused` | PostgreSQL is not running, or the port is not 5432 |
| `DATABASE_URL is not set` | `.env` is missing: copy `.env.example` |
| `STOP: fewer than 20 VAL windows` (script 06) | An action is too rare in validation: report it to the team |
| oneDNN or GPU messages from TensorFlow | Harmless information |

## Project structure

    config.py            shared constants and paths
    src/data/            loader, cleaning, windows, split
    src/agents/          filter, RNN and response agents, message contract
    src/simulation/      simulated network
    src/database/        PostgreSQL tables and functions
    src/pipeline.py      SIEMPipeline (run_window, run_batch)
    src/evaluation.py    metrics used by script 08
    scripts/             01 to 08 (see above)
    app.py               Streamlit interface
    tests/  docs/  reports/
    data/  models/       created locally, not in Git

Never commit `.env`, `data/`, `models/` or `.venv`.