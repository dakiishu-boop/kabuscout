"""保有中に値段が途切れた銘柄（上場廃止など）を、最後の終値で売ったものとして現金にする（ジャーナル §118、§108 の T-08）。
前は、銘柄一覧から外れて列が無くなると保有のまま買値で残り、枠を1つふさいでいた。列があって値段だけ途切れると、
期限の日に損益が空のまま決済されていた。"""
import numpy as np
import pandas as pd
import pytest

from kabuscout import data, paper
from tests.test_paper_split import CODE, bars, idx, play

LAST = 3  # idx[3] が最後に値段があった日（買ったのは idx[1] の寄付 1,502 円・100株）
PNL = (1512 * 0.999 - 1502 * 1.001) * 100  # idx[3] の終値 1,512 円で売った場合


def like_indicators(b):
    """本番の指標（indicators.compute）と同じ埋め方: 終値は5営業日まで前の値、始値・高値・安値は終値で埋める。"""
    c = b["close"].ffill(limit=5)
    return {k: (c if k == "close" else v.fillna(c)) for k, v in b.items()}


def cut(i):
    b = bars()
    for k in b:
        b[k].loc[idx[LAST + 1]:, CODE] = np.nan
    return like_indicators(b)


def test_price_gap_closes_at_the_last_close(cfg):
    con, out, p = play(cfg, cut)
    assert (p["status"], p["reason"]) == ("closed", "値段の途切れ（上場廃止など）")
    assert p["exit"] == pytest.approx(1512.0)
    assert p["exit_date"] == idx[LAST + paper.GAP_DAYS].strftime("%Y-%m-%d")  # 指標の埋め（5日）が切れた日
    assert p["pnl"] == pytest.approx(PNL, abs=1)
    assert out["equity"] == pytest.approx(1_000_000 + PNL, abs=1)


def test_short_gap_is_not_a_delisting(cfg):
    def days(i):
        b = bars()
        for k in b:
            b[k].loc[idx[4]:idx[7], CODE] = np.nan  # 4日だけ値段が無い（売買停止など）→ 埋めた値のまま持ち続け、期限で売る
        return like_indicators(b)
    _, _, p = play(cfg, days)
    assert (p["reason"], p["exit"]) == ("期限", 1540.0)


def gone(i):
    b = bars()
    if i > LAST:  # 銘柄一覧から外れて、指標の表に列が無くなる
        b = {k: v.drop(columns=[CODE]).assign(**{"1111": 1.0}) for k, v in b.items()}
    return b


def test_dropped_from_the_universe_uses_the_stored_price(cfg):
    b = bars()
    data.PriceStore(cfg["data"]["price_dir"]).save({k: v.iloc[: LAST + 1] for k, v in b.items()} | {"volume": b["close"] * 0 + 1e5})
    _, out, p = play(cfg, gone)
    assert (p["status"], p["exit"]) == ("closed", pytest.approx(1512.0))
    assert p["reason"].startswith("値段の途切れ（銘柄一覧から外れた")
    assert p["exit_date"] == idx[LAST + 1].strftime("%Y-%m-%d")
    assert out["equity"] == pytest.approx(1_000_000 + PNL, abs=1)


def test_dropped_without_any_price_is_recorded_at_cost(cfg):
    _, out, p = play(cfg, gone)
    assert (p["status"], p["exit"]) == ("closed", 1502.0)
    assert p["pnl"] == pytest.approx(-1502 * 0.002 * 100, abs=1)  # 往復コストだけ
    assert out["open"] == 0


def test_pending_order_without_a_next_open_is_cancelled(cfg):
    def days(i):
        return {k: v.drop(columns=[CODE]).assign(**{"1111": 1.0}) for k, v in bars().items()} if i >= 1 else bars()
    con, _, p = play(cfg, days)
    assert p["status"] == "cancelled" and "寄付の値段が無い" in p["reason"]
