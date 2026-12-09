"""日経平均（^N225）がその日に無いときの扱い（ジャーナル §126、ユーザーの決定 2026-12-08）。
- 前の営業日の値で黙って判定しない（最新日の指数は埋めずに空のまま → 地合い・日経平均に対する強さは空）
- 新規の買いの判定だけを見送り、手仕舞い・損切りは動かす
- 夕方〜夜中の起動は「まだ」として次の起動に回し、翌朝 7:30 より後の起動（8:17 の予備）で欠けていれば「新規の買いなし」として記録・通知
2026-11-30 の本番は ^N225 が 11/27 の値のまま判定していた（5日の騰落率 +4.03%、正しくは +6.44%）。"""
import inspect
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from kabuscout import data, db, paper, pipeline, report
from kabuscout.indicators import compute
from tests.test_paper_split import CODE, bars, idx


def test_market_series_fills_gaps_but_not_the_last_day():
    s = pd.Series([1.0, np.nan, 3.0, np.nan], index=pd.bdate_range("2026-11-24", periods=4))
    out = data.market_series(s, limit=5)
    assert out.iloc[1] == 1.0          # 途中の欠けは前の値で埋める（今まで通り）
    assert np.isnan(out.iloc[3])       # 最新日に指数が無ければ空のまま（前の日の値で黙って判定しない）


def _panel(n=90, missing_last=False):
    rng = np.random.default_rng(0)
    ix = pd.bdate_range("2026-06-01", periods=n)
    c = pd.DataFrame(1000 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, 4)), axis=0)), index=ix, columns=["^N225", "1001", "1002", "1003"])
    if missing_last:
        c.iloc[-1, 0] = np.nan
    return {"close": c, "open": c, "high": c * 1.01, "low": c * 0.99, "volume": c * 0 + 1e6}


def test_indicators_leave_market_features_empty_when_the_index_is_missing():
    full, miss = compute(_panel(), "^N225"), compute(_panel(missing_last=True), "^N225")
    for k in ("mkt_dev75", "mkt_ret5", "mkt_ret20", "mkt_vol20", "rs20", "rs60"):
        assert miss[k].iloc[-1].isna().all(), k                       # 前の日の値で埋めない
        pd.testing.assert_frame_equal(miss[k].iloc[:-1], full[k].iloc[:-1])  # 前の日までは変わらない
    assert miss["stress"].iloc[-1].iloc[0] == 0.0  # 危機の判定はできない（新規の買いは見送るので使われない）


def test_outcome_by_attempt():
    ok = pipeline.proxy_outcome(True, False, None)
    assert ok["buy"] and ok["status"] == "ok" and ok["note"] == ""
    first = pipeline.proxy_outcome(False, False, None)
    assert not first["buy"] and first["status"] == "no_proxy" and first["notify"]   # 最初は必ず通知
    again = pipeline.proxy_outcome(False, False, "no_proxy")
    assert not again["buy"] and again["status"] == "no_proxy" and not again["notify"]  # 18:23・20:43 はログだけ
    last = pipeline.proxy_outcome(False, True, "no_proxy")
    assert not last["buy"] and last["status"] == "ok" and last["notify"] and "新規の買いなし" in last["note"]
    late = pipeline.proxy_outcome(True, True, "no_proxy")  # 翌朝に指数が取れた → 普通に判定する
    assert late["buy"] and late["status"] == "ok"


def test_final_attempt_is_the_morning_run():
    d = pd.Timestamp("2026-11-30")
    assert not pipeline.final_attempt(d, datetime(2026, 11, 30, 15, 53))
    assert not pipeline.final_attempt(d, datetime(2026, 11, 30, 20, 43))
    assert not pipeline.final_attempt(d, datetime(2026, 12, 1, 2, 30))   # 夜中にずれた起動はまだ最後ではない
    assert pipeline.final_attempt(d, datetime(2026, 12, 1, 8, 17))
    assert pipeline.final_attempt(d, datetime(2026, 12, 1, 7, 48))       # 11/30 の本番が実際に判定した時刻


def _pick():
    return pd.DataFrame([dict(code="1111", name="候補", close=1000.0, atr=20.0, prob=np.nan, agreement=np.nan,
                              tp_atr=2.0, sl_atr=1.0, horizon=10, sector="?", final_score=1.0)])


def _stop_days(i):
    b = bars()
    b["low"].iloc[5] = 1400.0  # idx[5] に損切（買値 1,502 − 30 = 1,472）を割る
    for k in b:
        b[k]["1111"] = 1000.0
    return b


@pytest.mark.parametrize("proxy_ok", [False, True])
def test_stop_runs_and_new_buys_wait_for_the_index(cfg, proxy_ok):
    """指数が無い日（idx[5]）: 保有の損切りは動き、その日の新規の注文は出ない。指数がある日は注文が出る。"""
    con = db.connect(cfg["data"]["db_path"])  # idx[0] の注文 → idx[1] の寄付で買い、idx[5] に損切
    cfg["labeling"]["stop_mode"] = "intraday"
    con.execute("INSERT INTO paper_positions(signal_date,code,name,atr,tp_atr,sl_atr,horizon,capital,status) "
                "VALUES (?,?,'テスト',30.0,2.0,1.0,10,1000000,'pending')", (idx[0].strftime("%Y-%m-%d"), CODE))
    con.execute("INSERT INTO signals(date,code,close) VALUES (?,?,?)", (idx[0].strftime("%Y-%m-%d"), CODE, 1500.0))
    con.commit()
    po = pipeline.proxy_outcome(proxy_ok, False, None)
    for i in range(0, 6):
        ind = {k: v.iloc[: i + 1] for k, v in _stop_days(i).items()}
        ind["mkt_dev75"] = ind["close"] * 0 + (np.nan if (i == 5 and not proxy_ok) else 0.01)
        ind["mkt_ret20"] = ind["mkt_dev75"]
        top = _pick() if i == 5 else _pick().iloc[0:0]
        buy = top if po["buy"] else top.iloc[0:0]  # run_daily と同じ絞り方
        paper.step(con, cfg, ind, buy, idx[i])
    pos = pd.read_sql("SELECT * FROM paper_positions ORDER BY id", con)
    held = pos[pos["code"] == CODE].iloc[0]
    assert (held["status"], held["reason"]) == ("closed", "損切")  # 指数が無くても損切りは動く
    new = pos[pos["signal_date"] == idx[5].strftime("%Y-%m-%d")]
    assert len(new) == (1 if proxy_ok else 0)                      # 指数が無い日は新規の注文なし


def test_run_daily_passes_only_the_gated_candidates_to_every_account():
    """run_daily の口座（本番・比較用 3 つ）が、絞った候補（buy）だけで注文する（top をそのまま渡す経路が無い）。"""
    src = inspect.getsource(pipeline.run_daily)
    assert "paper.step(con, cfg, ind, top" not in src
    assert src.count("paper.step(con, cfg, ind, buy") == 3
    assert 'buy=po["buy"]' in src
    assert "top if buy else top.iloc[0:0]" in inspect.getsource(pipeline._rev_account)


def test_report_shows_the_missing_index():
    rep = dict(market=dict(mood="不明", mkt_dev75=np.nan, mkt_ret20=np.nan, breadth25=0.5), date_label="11/30",
               n_scanned=1, n_signals=0, picks=[], proxy_note=pipeline.proxy_outcome(False, False, None)["note"],
               site_url="", paper=None)
    assert "新規の買いの判定を見送りました" in report.ntfy_text(rep)
