"""Tests for the cleaning and feature preparation, on a tiny fake DataFrame."""
import pandas as pd

from src.data.preprocess import (
    CATEGORICAL,
    IDENTIFIERS,
    clean_attack_cat,
    clean_ports,
    fit_categories,
    preprocess,
)


def fake_raw():
    """Small DataFrame with the same kinds of problems as the real file."""
    return pd.DataFrame(
        {
            "srcip": ["b", "a", "a", "b"],
            "sport": ["80", "0x000b", "-", "1390"],
            "dstip": ["x", "y", "x", "y"],
            "dsport": ["53", "0xc0a8", "-", "80"],
            "proto": ["tcp", "udp", "tcp", "icmp"],
            "state": ["CON", "FIN", "CON", "INT"],
            "service": ["dns", "-", "http", "-"],
            "dur": [0.1, 0.2, 0.3, 0.4],
            "ct_ftp_cmd": [None, 1, None, 0],
            "ct_flw_http_mthd": [0, None, 2, 0],
            "is_ftp_login": [0, 0, None, 1],
            "Stime": [4, 3, 1, 2],
            "Ltime": [5, 4, 2, 3],
            "attack_cat": [None, " Fuzzers", "Backdoor", "Exploits "],
            "Label": [0, 1, 1, 1],
        }
    )


def test_attack_cat_is_clean():
    cleaned = clean_attack_cat(fake_raw()["attack_cat"])
    assert list(cleaned) == ["Normal", "Fuzzers", "Backdoors", "Exploits"]


def test_ports_become_numbers():
    ports = clean_ports(fake_raw()["dsport"])
    assert list(ports) == [53, 0xC0A8, -1, 80]
    assert ports.dtype == "int64"


def test_rows_are_sorted_by_source_then_time():
    flows, _, _ = preprocess(fake_raw())
    assert list(flows["srcip"]) == ["a", "a", "b", "b"]
    assert list(flows["Stime"]) == [1, 3, 2, 4]


def test_no_missing_values_in_features():
    flows, feature_columns, _ = preprocess(fake_raw())
    assert not flows[feature_columns].isna().any().any()


def test_no_identifier_in_feature_list():
    _, feature_columns, _ = preprocess(fake_raw())
    for name in IDENTIFIERS + CATEGORICAL:
        assert name not in feature_columns


def test_one_hot_keeps_top_values_and_other():
    df = fake_raw()
    categories = fit_categories(df, top_n=1)
    assert categories["proto"] == ["icmp"] or categories["proto"] == ["tcp"]
    flows, feature_columns, _ = preprocess(df, categories=categories)
    assert "proto_other" in feature_columns
    proto_cols = [c for c in feature_columns if c.startswith("proto_")]
    assert flows[proto_cols].sum(axis=1).eq(1).all()  # exactly one 1 per row


def test_output_keeps_identifiers_and_labels():
    flows, _, _ = preprocess(fake_raw())
    for col in ("srcip", "dstip", "dsport", "Stime", "attack_cat", "Label"):
        assert col in flows.columns
