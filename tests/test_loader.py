"""Tests for the raw data loader, using tiny fake files."""
from src.data.loader import load_column_names, load_raw


def make_files(tmp_path):
    """Create a fake features file and a fake raw file with a byte order mark."""
    features = tmp_path / "features.csv"
    features.write_text(
        "No.,Name,Type ,Description\r\n"
        "1,srcip,nominal,Source IP\r\n"
        "2,ct_src_ ltm,Integer,Weird name\r\n"
        "3,Label,Integer,0 or 1\r\n",
        encoding="latin-1",
    )
    raw = tmp_path / "raw.csv"
    raw.write_text("﻿59.166.0.0,3,0\n59.166.0.1,5,1\n", encoding="utf-8")
    return raw, features


def test_column_names_are_stripped(tmp_path):
    _, features = make_files(tmp_path)
    assert load_column_names(features) == ["srcip", "ct_src_ltm", "Label"]


def test_load_raw_uses_names_and_ignores_bom(tmp_path):
    raw, features = make_files(tmp_path)
    df = load_raw(raw_path=raw, features_path=features)
    assert list(df.columns) == ["srcip", "ct_src_ltm", "Label"]
    assert df.shape == (2, 3)
    assert df.loc[0, "srcip"] == "59.166.0.0"  # no BOM glued to the first value


def test_load_raw_respects_max_rows(tmp_path):
    raw, features = make_files(tmp_path)
    df = load_raw(max_rows=1, raw_path=raw, features_path=features)
    assert len(df) == 1
