"""Build the windows, split them and scale the features (Step 5).

Run from the project root:  python scripts/03_make_windows.py
Needs the outputs of scripts/02_preprocess.py.
Outputs: data/processed/windows_{train,val,test}.npz,
data/processed/windows_meta_{train,val,test}.parquet, models/scaler.joblib
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from src.data.split import apply_scaler, fit_scaler, split_indices  # noqa: E402
from src.data.windows import build_windows  # noqa: E402

MIN_WINDOWS = 20  # a category with fewer windows in a split is reported


def main():
    """Load the cleaned flows, build and split the windows, scale and save."""
    flows = pd.read_parquet(config.DATA_PROCESSED / "flows.parquet")
    feature_columns = json.loads((config.MODELS_DIR / "feature_columns.json").read_text())

    data = build_windows(flows, feature_columns)
    X, y, y_flows, ids, meta = (data[k] for k in ("X", "y", "y_flows", "window_ids", "meta"))
    print(f"Windows: {len(X)}  X shape: {X.shape}  features: {len(feature_columns)}")

    splits = dict(zip(("train", "val", "test"), split_indices(y)))

    scaler = fit_scaler(X[splits["train"]])  # train windows only
    joblib.dump(scaler, config.MODELS_DIR / "scaler.joblib")

    rows = []
    for name, idx in splits.items():
        np.savez(
            config.DATA_PROCESSED / f"windows_{name}.npz",
            X=apply_scaler(scaler, X[idx]),
            y=y[idx],
            y_flows=y_flows[idx],
            window_ids=ids[idx],
        )
        meta.iloc[idx].reset_index(drop=True).to_parquet(
            config.DATA_PROCESSED / f"windows_meta_{name}.parquet", index=False
        )
        rows.append((name, len(idx), int(y[idx].sum()), y[idx].mean() * 100))

    print("\nSplit        windows   attack windows   attack %")
    for name, n, attacks, pct in rows:
        print(f"{name:<10} {n:>9} {attacks:>16} {pct:>10.2f}")

    print("\nWindows per attack_cat in each split:")
    table = pd.DataFrame(
        {name: meta.iloc[idx]["attack_cat"].value_counts() for name, idx in splits.items()}
    ).fillna(0).astype(int)
    print(table.to_string())
    rare = [(c, s) for c in table.index for s in table.columns if c != "Normal" and table.loc[c, s] < MIN_WINDOWS]
    if rare:
        print(f"\nCategories with fewer than {MIN_WINDOWS} windows in a split (report them):")
        for category, split in rare:
            print(f"  {category} in {split}: {table.loc[category, split]}")

    print(f"\nSaved in {config.DATA_PROCESSED} and {config.MODELS_DIR / 'scaler.joblib'}")


if __name__ == "__main__":
    main()
