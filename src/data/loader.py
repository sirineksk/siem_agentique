"""Load the raw UNSW-NB15 files (no cleaning here, see preprocess.py)."""
import pandas as pd

import config

RAW_FILE = "UNSW-NB15_1.csv"
FEATURES_FILE = "NUSW-NB15_features.csv"


def load_column_names(features_path=None):
    """Return the ordered column names from the features file.

    Spaces are stripped, including spaces inside a name
    (the file contains 'ct_src_ ltm'). Capitalization is kept.
    """
    features_path = features_path or config.DATA_RAW / FEATURES_FILE
    features = pd.read_csv(features_path, encoding="latin-1")
    features.columns = [c.strip() for c in features.columns]
    return [name.replace(" ", "").strip() for name in features["Name"]]


def load_raw(max_rows=None, raw_path=None, features_path=None):
    """Read UNSW-NB15_1.csv (no header) using the names of the features file.

    max_rows limits the number of rows read (default: config.MAX_ROWS).
    The raw data is returned as is: nothing is cleaned or converted.
    """
    raw_path = raw_path or config.DATA_RAW / RAW_FILE
    if max_rows is None:
        max_rows = config.MAX_ROWS
    names = load_column_names(features_path)
    return pd.read_csv(
        raw_path,
        header=None,
        names=names,
        nrows=max_rows,
        encoding="utf-8-sig",  # the file starts with a byte order mark
        low_memory=False,
    )
