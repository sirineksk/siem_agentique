"""Clean the raw flows and build the model features (Step 4).

Output of preprocess(): the cleaned flows (identifiers + labels + features),
the ordered feature list and the categories kept for the one-hot encoding.
"""
import json

import pandas as pd

import config

# Columns never given to the models (used only for grouping and display)
IDENTIFIERS = ["srcip", "dstip", "sport", "dsport", "Stime", "Ltime", "attack_cat", "Label"]
CATEGORICAL = ["proto", "state", "service"]
BLANK_TO_ZERO = ["ct_ftp_cmd", "ct_flw_http_mthd", "is_ftp_login"]
# Columns kept in the output file next to the features
KEPT_COLUMNS = ["srcip", "dstip", "sport", "dsport", "Stime", "attack_cat", "Label"]
TOP_N = 10  # most frequent values kept per categorical column (+ 'other')


def clean_attack_cat(series):
    """Strip spaces, empty -> 'Normal', and unify 'Backdoor' with 'Backdoors'."""
    cleaned = series.fillna("Normal").astype(str).str.strip()
    return cleaned.replace({"": "Normal", "Backdoor": "Backdoors"})


def _to_port(value):
    """Convert one port value to an int (hex such as '0xc0a8' is decoded, else -1)."""
    try:
        return int(value)
    except (TypeError, ValueError):
        pass
    try:
        return int(str(value), 16)
    except ValueError:
        return -1


def clean_ports(series):
    """Make a port column numeric: hex values are decoded, impossible ones become -1."""
    numbers = pd.to_numeric(series, errors="coerce")
    bad = numbers.isna()
    if bad.any():
        numbers = numbers.astype("float64")
        numbers[bad] = series[bad].map(_to_port)
    return numbers.astype("int64")


def fit_categories(df, top_n=TOP_N):
    """Return the top_n most frequent values of each categorical column."""
    categories = {}
    for col in CATEGORICAL:
        counts = df[col].astype(str).value_counts()
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        categories[col] = [value for value, _ in ranked[:top_n]]
    return categories


def encode_categories(df, categories):
    """One-hot encode the categorical columns using the given categories + 'other'."""
    columns = {}
    for col, values in categories.items():
        text = df[col].astype(str)
        for value in values:
            columns[f"{col}_{value}"] = (text == value).astype("uint8")
        columns[f"{col}_other"] = (~text.isin(values)).astype("uint8")
    return pd.DataFrame(columns, index=df.index)


def preprocess(df, categories=None):
    """Clean the raw DataFrame and build the features.

    Returns (flows, feature_columns, categories). If categories is None
    they are computed from df (training time); otherwise they are reused.
    """
    df = df.copy()
    df["attack_cat"] = clean_attack_cat(df["attack_cat"])
    for col in ("sport", "dsport"):
        df[col] = clean_ports(df[col])
    for col in BLANK_TO_ZERO:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df = df.drop_duplicates().reset_index(drop=True)

    df = df.sort_values(["srcip", "Stime"], kind="stable").reset_index(drop=True)

    if categories is None:
        categories = fit_categories(df)
    numeric = [c for c in df.columns if c not in IDENTIFIERS and c not in CATEGORICAL]
    onehot = encode_categories(df, categories)
    feature_columns = numeric + list(onehot.columns)

    flows = pd.concat([df[KEPT_COLUMNS], df[numeric], onehot], axis=1)
    return flows, feature_columns, categories


def save_outputs(flows, feature_columns, categories):
    """Save flows.parquet, feature_columns.json and categories.json."""
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    flows.to_parquet(config.DATA_PROCESSED / "flows.parquet", index=False)
    (config.MODELS_DIR / "feature_columns.json").write_text(
        json.dumps(feature_columns, indent=2), encoding="utf-8"
    )
    (config.MODELS_DIR / "categories.json").write_text(
        json.dumps(categories, indent=2), encoding="utf-8"
    )
