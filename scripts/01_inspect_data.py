"""Inspect the raw data and write reports/data_inspection.md (Step 3).

Run from the project root:  python scripts/01_inspect_data.py
Nothing is cleaned or modified here: the report only describes the file.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

import config  # noqa: E402
from src.data.loader import load_raw  # noqa: E402

REQUIRED = ["srcip", "dstip", "Stime", "Label", "attack_cat"]


def fmt_time(epoch):
    """Format a Unix timestamp as a UTC date string."""
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def table(df, index_name, value_name):
    """Render a two-column Markdown table from a Series."""
    lines = [f"| {index_name} | {value_name} |", "|---|---|"]
    for key, value in df.items():
        lines.append(f"| `{key!r}` | {value} |")
    return "\n".join(lines)


def main():
    """Load the data, compute the facts and save the report."""
    df = load_raw()
    out = ["# Data inspection report", "", f"File: `{config.DATA_RAW.name}/UNSW-NB15_1.csv` (raw, nothing modified)", ""]

    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        print(f"STOP: required columns missing: {missing_cols}")
        sys.exit(1)
    out += [f"Required columns present: {', '.join(f'`{c}`' for c in REQUIRED)}", ""]

    out += ["## Shape", "", f"{df.shape[0]} rows x {df.shape[1]} columns", ""]

    out += ["## Column types", "", "| Column | dtype |", "|---|---|"]
    out += [f"| `{c}` | {t} |" for c, t in df.dtypes.items()]
    out += [""]

    na = df.isna().sum()
    na = na[na > 0]
    out += ["## Missing values (columns with at least one)", ""]
    out += [table(na, "Column", "Missing")] if len(na) else ["None."]
    out += [""]

    out += ["## Label", "", table(df["Label"].value_counts(dropna=False), "Label", "Rows"), ""]
    ratio = df["Label"].mean() * 100
    out += [f"Attack share: {ratio:.2f}%", ""]

    out += ["## attack_cat (exact values, after reading, before any cleaning)", ""]
    out += [table(df["attack_cat"].value_counts(dropna=False), "attack_cat", "Rows"), ""]
    out += ["Values shown with `repr` so leading or trailing spaces are visible.", ""]

    non_numeric = {}
    for col in ("sport", "dsport"):
        converted = pd.to_numeric(df[col], errors="coerce")
        non_numeric[col] = int(converted.isna().sum() - df[col].isna().sum())
    out += ["## Port columns", "", f"Non-numeric values (not counting blanks): sport={non_numeric['sport']}, dsport={non_numeric['dsport']}", ""]

    per_src = df.groupby("srcip").size()
    full = int((per_src >= config.WINDOW_SIZE).sum())
    windows = int((per_src // config.WINDOW_SIZE).sum())
    out += ["## Source addresses and windows", ""]
    out += [f"- Unique `srcip`: {per_src.size}"]
    out += [f"- Flows per `srcip`: min={per_src.min()}, median={per_src.median():.0f}, max={per_src.max()}"]
    out += [f"- `srcip` with at least {config.WINDOW_SIZE} flows: {full}"]
    out += [f"- Windows of {config.WINDOW_SIZE} flows (no overlap): {windows}"]
    kept = windows * config.WINDOW_SIZE
    out += [f"- Flows kept in windows: {kept} of {len(df)} ({kept / len(df) * 100:.1f}%)", ""]

    out += ["## Stime range", "", f"{fmt_time(df['Stime'].min())} to {fmt_time(df['Stime'].max())} (UTC)", ""]

    config.REPORTS_DIR.mkdir(exist_ok=True)
    path = config.REPORTS_DIR / "data_inspection.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    print(f"\nReport saved to {path}")


if __name__ == "__main__":
    main()
