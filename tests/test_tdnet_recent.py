"""スクリーニングの前に直近の適時開示を取る（ジャーナル §109）。"""
import json

import numpy as np
import pandas as pd

from kabuscout import events, tdnet


def _fake_api(monkeypatch, calls, day="20240510"):
    class R:
        def __init__(self, url):
            self.day = url.split("/")[-1][:8]

        def raise_for_status(self):
            pass

        def json(self):
            if self.day != day:
                return {"items": []}
            items = [dict(pubdate="2024-05-10 11:30:00", company_code="30030", title="自己株式の取得に係る事項の決定に関するお知らせ"),
                     dict(pubdate="2024-05-10 16:00:00", company_code="40040", title="自己株式の取得に係る事項の決定に関するお知らせ"),
                     dict(pubdate="2024-05-10 12:00:00", company_code="50050", title="役員の異動に関するお知らせ")]
            return {"items": [{"Tdnet": t} for t in items]}

    monkeypatch.setattr(tdnet.requests, "get", lambda url, **kw: calls.append(url) or R(url))
    monkeypatch.setattr(tdnet.time, "sleep", lambda s: None)


def _setup(tmp_path):
    cfg = {"data": {"db_path": tmp_path / "kabu.db"}}
    old = pd.DataFrame({"pubdate": pd.to_datetime(["2024-05-01 15:00"]), "code": ["1001"],
                        "title": ["2024年3月期 決算短信"], "events": ["earnings"]})
    old.to_parquet(tmp_path / "tdnet.parquet")
    (tmp_path / "tdnet.json").write_text(json.dumps(["20240501"]))
    return cfg


def test_update_recent_adds_rows_and_keeps_done_list(tmp_path, monkeypatch):
    calls = []
    _fake_api(monkeypatch, calls)
    cfg = _setup(tmp_path)
    n = tdnet.update_recent(cfg, today=pd.Timestamp("2024-05-10 15:55"))
    assert n == 2 and len(calls) == 8  # 7日前〜今日。分類の無い題名（役員の異動）は保存しない
    td = tdnet.load(cfg)
    assert set(td["code"]) == {"1001", "3003", "4004"}
    assert json.loads((tmp_path / "tdnet.json").read_text()) == ["20240501"]  # 取得済みの日の記録は変えない
    calls.clear()
    assert tdnet.update_recent(cfg, today=pd.Timestamp("2024-05-10")) == 0 and len(tdnet.load(cfg)) == 3  # 二度目は増えない


def test_update_recent_leaves_first_fetch_to_collect_extra(tmp_path, monkeypatch):
    calls = []
    _fake_api(monkeypatch, calls)
    assert tdnet.update_recent({"data": {"db_path": tmp_path / "kabu.db"}}) == 0 and not calls


def test_update_recent_survives_a_failed_day(tmp_path, monkeypatch):
    cfg = _setup(tmp_path)

    def boom(url, **kw):
        raise OSError("down")

    monkeypatch.setattr(tdnet.requests, "get", boom)
    monkeypatch.setattr(tdnet.time, "sleep", lambda s: None)
    assert tdnet.update_recent(cfg, today=pd.Timestamp("2024-05-10")) == 0 and len(tdnet.load(cfg)) == 1


def test_intraday_disclosure_is_usable_the_same_day(tmp_path, monkeypatch):
    """取った後は、場中の開示がその日の特徴量に入る（過去の検証と同じ）。15時以降は翌営業日から。"""
    calls = []
    _fake_api(monkeypatch, calls)
    cfg = _setup(tmp_path)
    tdnet.update_recent(cfg, today=pd.Timestamp("2024-05-10"))
    idx = pd.bdate_range("2024-04-01", "2024-05-10")
    close = pd.DataFrame(1.0, index=idx, columns=["3003", "4004"])
    age = events.wide_features(tdnet.load(cfg), close)["ev_buyback_age"]
    assert age.loc["2024-05-10", "3003"] == 0
    assert np.isnan(age.loc["2024-05-10", "4004"])


def test_morning_rescue_run_does_not_see_the_future():
    """朝 8:17 の予備起動（前の営業日の分を処理）で今朝の開示を取っても、前の営業日の特徴量には入らない。"""
    td = pd.DataFrame({"pubdate": pd.to_datetime(["2024-05-13 08:00", "2024-05-10 17:00"]), "code": ["3003", "4004"],
                       "title": ["自己株式の取得", "自己株式の取得"], "events": ["buyback", "buyback"]})
    idx = pd.bdate_range("2024-04-01", "2024-05-10")
    age = events.wide_features(td, pd.DataFrame(1.0, index=idx, columns=["3003", "4004"]))["ev_buyback_age"]
    assert age.isna().all().all()
