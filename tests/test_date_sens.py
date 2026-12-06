"""research/date_sens.py（AI の日付への敏感さ、ジャーナル §115）の部品。作り物のデータだけで確かめる。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import date_sens as dsn  # noqa: E402


def _bt(p: Path, max_dd: float) -> Path:
    p.write_text(json.dumps({"start": "2008-01-04", "end": "2026-12-04", "stats": {"ai": {"max_dd": max_dd}}}))
    return p


def test_stop_line_adds_ten_points(tmp_path):
    r = dsn.stop_line(_bt(tmp_path / "backtest.json", -0.286), created="2026-12-07T16:10:00+09:00")
    assert r["review"] == pytest.approx(0.286)
    assert r["line"] == pytest.approx(0.386)
    assert r["data_end"] == "2026-12-04"
    assert r["created"] == "2026-12-07T16:10:00+09:00"


def test_stop_line_refuses_pre_fix(tmp_path):
    with pytest.raises(SystemExit):
        dsn.stop_line(_bt(tmp_path / "backtest.json", -0.286), created="2026-12-03T16:10:00+09:00")


def test_freeze_does_not_overwrite(tmp_path):
    out = tmp_path / "frozen.json"
    a = dsn.freeze(out, dict(line=0.386, fp="aaa"))
    b = dsn.freeze(out, dict(line=0.50, fp="bbb"))
    assert a["line"] == b["line"] == pytest.approx(0.386)
    assert json.loads(out.read_text())["fp"] == "aaa"


def _cal():
    idx = pd.bdate_range("2002-01-01", "2026-11-30")
    closed = pd.DatetimeIndex([idx[5], idx[300], idx[4000]])
    return idx, closed


def test_pick_days_count_and_exclusions():
    idx, closed = _cal()
    p = dsn.pick_days(idx, closed, n=102, seed=2000)
    assert len(p) == 102 and p.is_unique
    assert not p.isin(closed).any()
    assert idx.max() not in p


def test_pick_days_proportional():
    idx, closed = _cal()
    p = dsn.pick_days(idx, closed, n=102, seed=2000)
    normal = idx[~idx.isin(closed) & (idx < idx.max())]
    share = pd.Series(normal.year).value_counts().sort_index() * 102 / len(normal)
    got = pd.Series(p.year).value_counts().reindex(share.index, fill_value=0)
    assert ((got >= np.floor(share)) & (got <= np.ceil(share))).all()
    assert got.sum() == 102


def test_pick_days_deterministic():
    idx, closed = _cal()
    a, b = dsn.pick_days(idx, closed, seed=2000), dsn.pick_days(idx, closed, seed=2000)
    assert a.equals(b)
    assert not a.equals(dsn.pick_days(idx, closed, seed=2001))


def test_patch_keeps_real_closed(monkeypatch):
    from kabuscout import data
    real = pd.DatetimeIndex(["2018-07-16"])
    monkeypatch.setattr(data.PriceStore, "closed_days", lambda self: real)
    extra = pd.DatetimeIndex(["2020-03-02", "2021-05-06"])
    store = data.PriceStore.__new__(data.PriceStore)
    with dsn.patch_closed_days(extra):
        got = store.closed_days()
        assert set(real) | set(extra) == set(got)
    assert store.closed_days().equals(real)
