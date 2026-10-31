"""Clean the raw data and save flows.parquet (Step 4).

Run from the project root:  python scripts/02_preprocess.py
Outputs: data/processed/flows.parquet, models/feature_columns.json,
models/categories.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.data.loader import load_raw  # noqa: E402
from src.data.preprocess import preprocess, save_outputs  # noqa: E402


def main():
    """Load, clean, build the features and save the results."""
    raw = load_raw()
    flows, feature_columns, categories = preprocess(raw)
    save_outputs(flows, feature_columns, categories)

    print(f"Rows: {len(flows)}")
    print(f"Number of features: {len(feature_columns)}")
    print("attack_cat after cleaning:")
    print(flows["attack_cat"].value_counts().to_string())
    for col, values in categories.items():
        print(f"{col}: {values}")
    print(f"Saved to {config.DATA_PROCESSED / 'flows.parquet'}")


if __name__ == "__main__":
    main()
