"""Tests for the windows, the split and the scaler, on small fake data."""
import numpy as np
import pandas as pd

from src.data.split import apply_scaler, fit_scaler, split_indices
from src.data.windows import build_windows, window_indices

SIZE = 3  # small windows for the tests


def fake_flows():
    """Source 'a' has 7 flows (2 windows + 1 leftover), 'b' has 3, 'c' has 2 (dropped)."""
    rows = []
    for src, n in (("a", 7), ("b", 3), ("c", 2)):
        for t in range(n):
            rows.append({"srcip": src, "dstip": f"d{t % 2}", "dsport": 80 + t, "Stime": t, "f1": float(t), "f2": 1.0})
    flows = pd.DataFrame(rows)
    flows["Label"] = 0
    flows["attack_cat"] = "Normal"
    # window 2 of source 'a' (rows 3-5) holds two Fuzzers and one Exploits flow
    flows.loc[[3, 4], ["Label", "attack_cat"]] = [1, "Fuzzers"]
    flows.loc[5, ["Label", "attack_cat"]] = [1, "Exploits"]
    return flows


def test_leftover_and_short_sources_are_dropped():
    index = window_indices(fake_flows()["srcip"].to_numpy(), SIZE, SIZE)
    assert index.shape == (3, SIZE)  # a: 2 windows, b: 1 window, c: none
    assert index.tolist() == [[0, 1, 2], [3, 4, 5], [7, 8, 9]]


def test_windows_do_not_overlap():
    index = window_indices(fake_flows()["srcip"].to_numpy(), SIZE, SIZE)
    assert len(np.unique(index)) == index.size


def test_build_windows_shapes_and_labels():
    data = build_windows(fake_flows(), ["f1", "f2"], window_size=SIZE, stride=SIZE)
    assert data["X"].shape == (3, SIZE, 2)
    assert data["y_flows"].shape == (3, SIZE)
    assert list(data["y"]) == [0, 1, 0]
    assert list(data["window_ids"]) == ["w000001", "w000002", "w000003"]


def test_window_metadata():
    meta = build_windows(fake_flows(), ["f1", "f2"], window_size=SIZE, stride=SIZE)["meta"]
    assert list(meta["attack_cat"]) == ["Normal", "Fuzzers", "Normal"]
    assert list(meta["srcip"]) == ["a", "a", "b"]
    assert meta.loc[1, "unique_dst_ips"] == 2
    assert meta.loc[1, "unique_dst_ports"] == 3
    assert meta.loc[0, "dstip_main"] == "d0"


def test_no_window_in_two_splits_and_all_used():
    y = np.array([0] * 90 + [1] * 10)
    train, val, test = split_indices(y, seed=42)
    assert not set(train) & set(val)
    assert not set(train) & set(test)
    assert not set(val) & set(test)
    assert len(train) + len(val) + len(test) == len(y)
    assert (len(train), len(val), len(test)) == (60, 20, 20)
    for part in (train, val, test):  # same attack ratio everywhere (stratified)
        assert y[part].mean() == 0.1


def test_split_is_reproducible():
    y = np.array([0] * 90 + [1] * 10)
    first = split_indices(y, seed=42)
    second = split_indices(y, seed=42)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))


def test_scaler_is_fitted_on_train_only():
    rng = np.random.default_rng(0)
    train = rng.normal(5, 2, size=(20, SIZE, 2)).astype("float32")
    other = rng.normal(50, 2, size=(20, SIZE, 2)).astype("float32")
    scaler = fit_scaler(train)
    assert np.allclose(scaler.mean_, train.reshape(-1, 2).mean(axis=0), atol=1e-4)
    assert abs(scaler.mean_[0] - other.reshape(-1, 2).mean()) > 30  # not influenced by other data
    scaled = apply_scaler(scaler, other)
    assert scaled.shape == other.shape and scaled.dtype == np.float32
    assert scaled.mean() > 10  # other data is far from the train distribution
