"""夜間 フェーズ3: データの指紋（kabuscout/snapshot.py）と台帳への記録。"""
import json

import numpy as np
import pandas as pd

import pytest

from kabuscout import ledger, snapshot


@pytest.fixture(autouse=True)
def _clear_fp():
    ledger.set_data_fp(None)
    yield
    ledger.set_data_fp(None)


def _df(days=5, codes=("1001", "1002")):
    d = pd.bdate_range("2026-12-01", periods=days)
    rows = [dict(date=x, code=c, a=float(i), b=i % 3) for i, (x, c) in enumerate((x, c) for x in d for c in codes)]
    return pd.DataFrame(rows)


def _cfg(tmp_path):
    return {"data": {"db_path": tmp_path / "kabuscout.db"}}


def test_sha_ignores_row_and_column_order_but_not_values():
    df = _df()
    sh = snapshot.frame_sha256(df)
    assert snapshot.frame_sha256(df.sample(frac=1, random_state=1)) == sh
    assert snapshot.frame_sha256(df[["b", "a", "code", "date"]]) == sh
    df2 = df.copy()
    df2.loc[3, "a"] += 1e-9
    assert snapshot.frame_sha256(df2) != sh


def test_record_no_snapshot_when_past_rows_unchanged(tmp_path):
    cfg = _cfg(tmp_path)
    df = _df(5)
    r1 = snapshot.check_and_record(cfg, df[df["date"] <= df["date"].unique()[3]], "a")
    r2 = snapshot.check_and_record(cfg, df, "b")  # 1日足しただけ
    assert "compared_with" not in r1 and r2["compared_with"]["same"] is True and "snapshot" not in r2
    assert not (tmp_path / "snapshots").exists()
    h = snapshot.history(cfg)
    assert [x["label"] for x in h] == ["a", "b"] and h[1]["rows"] == 10 and h[1]["last_date"] == "2026-12-07"


def test_record_saves_snapshot_and_warns_when_past_rows_changed(tmp_path, caplog):
    cfg = _cfg(tmp_path)
    df = _df(5)
    snapshot.check_and_record(cfg, df[df["date"] <= df["date"].unique()[3]], "a")
    df2 = df.copy()
    df2.loc[0, "a"] = 99.0  # 過去の行が書き換わった
    r = snapshot.check_and_record(cfg, df2, "b")
    assert r["compared_with"]["same"] is False
    p = tmp_path / "snapshots" / "2026-12-07.parquet"
    assert p.exists() and len(pd.read_parquet(p)) == 10
    assert any("合いません" in m for m in caplog.messages)


def test_same_day_same_data_matches(tmp_path):
    cfg = _cfg(tmp_path)
    df = _df(5)
    snapshot.check_and_record(cfg, df, "a")
    r = snapshot.check_and_record(cfg, df.sample(frac=1, random_state=2), "b")
    assert r["compared_with"]["same"] is True


def test_ledger_rows_carry_data_fingerprint(tmp_path):
    cfg = _cfg(tmp_path)
    snapshot.check_and_record(cfg, _df(), "gates")
    row = ledger.trial_row("x", {}, ["2026-12-01", "2026-12-07"], 1, {})
    assert row["data"]["rows"] == 10 and len(row["data"]["sha256"]) == 64
    ledger.set_data_fp(None)
    assert "data" not in ledger.trial_row("x", {}, None, 1, {})


def test_failure_does_not_raise(tmp_path):
    assert snapshot.check_and_record({"data": {"db_path": tmp_path / "no" / "x.db"}}, _df(), "a") == {}
