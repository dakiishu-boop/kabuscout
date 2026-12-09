"""異常値の足を消す判定（data.clean_panel）は、その日より前のデータだけを見る（§129、ユーザーの決定 2026-12-09）。
前は前後1週間の中央値（center=True）で、検証の表（先の日まである）と本番の表（その日で終わる）で消す足が変わり、
市場全体・業種の平均（breadth25・sector_mom20・rs_sector20）が 6,033 日中 45 日で小さくずれていた（lab-pall・lab-pdiag）。"""
import numpy as np
import pandas as pd
import pytest

from kabuscout import data, db, pool


def _panel(n=400, k=8, seed=0):
    rng = np.random.default_rng(seed)
    ix = pd.bdate_range("2020-01-01", periods=n)
    c = pd.DataFrame(1000 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, k)), axis=0)), index=ix, columns=[f"{1000 + i}" for i in range(k)])
    c.iloc[50, 1] /= 10       # 1日だけ 1/10（記録ミス）
    c.iloc[120, 2] *= 4       # 1日だけ 4倍
    c.iloc[200:, 3] *= 3      # ある日から3倍のまま（どの足を消すかが、先の日を見るかどうかで変わる形）
    c.iloc[-1, 4] /= 10       # 最後の日の記録ミス
    return {f: c * m for f, m in (("open", 1.0), ("high", 1.01), ("low", 0.99), ("close", 1.0))} | {"volume": c * 0 + 1e5}


def test_same_answer_whether_or_not_later_days_are_present():
    """どの日で切っても、その日までの結果は全期間で計算したときと同じ（先の日を見ていない）。"""
    p = _panel()
    full = data.clean_panel(p)
    for k in (30, 51, 121, 199, 200, 201, 203, 260, 399):
        part = data.clean_panel({f: x.iloc[:k] for f, x in p.items()})
        for f in p:
            pd.testing.assert_frame_equal(part[f], full[f].iloc[:k], check_freq=False)


def test_one_day_recording_errors_are_removed_and_neighbours_kept():
    p = _panel()
    c = data.clean_panel(p)["close"]
    assert np.isnan(c.iloc[50, 1]) and np.isfinite(c.iloc[49, 1]) and np.isfinite(c.iloc[51, 1])
    assert np.isnan(c.iloc[120, 2]) and np.isfinite(c.iloc[121, 2])
    assert np.isnan(c.iloc[-1, 4])    # 最後の日（本番が判定に使う日）の記録ミスも消える
    assert np.isfinite(c.iloc[:, 0]).all()


@pytest.fixture
def world(cfg):
    """2018-06-01 から1銘柄の株価が3倍のままになる（前の作り方では、検証の表だけ先の日を見てこの足を残していた）。"""
    rng = np.random.default_rng(3)
    ix = pd.bdate_range("2014-01-01", "2020-03-31")
    codes = [str(1000 + i) for i in range(10)] + ["^N225"]
    c = pd.DataFrame(1000 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (len(ix), len(codes))), axis=0)), index=ix, columns=codes)
    c.loc[c.index >= "2018-06-01", "1003"] *= 3
    v = pd.DataFrame(3e5, index=ix, columns=codes)
    data.PriceStore(cfg["data"]["price_dir"]).save(dict(open=c, high=c * 1.01, low=c * 0.99, close=c, volume=v))
    con = db.connect(cfg["data"]["db_path"])
    uni = pd.DataFrame(dict(code=codes[:-1], name=codes[:-1], sector33=list("AABBCCABCA"), market="プライム"))
    uni.to_sql("universe", con, if_exists="replace", index=False)
    return data.PriceStore(cfg["data"]["price_dir"]), uni


@pytest.mark.parametrize("day", ["2018-06-01", "2018-06-04", "2018-06-06"])
def test_prod_and_verify_paths_remove_the_same_bars(world, cfg, day):
    """本番の経路（その日で終わる窓）と検証の経路（先の日まである3年の区切り）で、その日の終値と3列が同じ。"""
    store, uni = world
    d = pd.Timestamp(day)
    P, _ = pool.build_window(store, cfg, uni, (d - pd.Timedelta(days=pool.RECENT_DAYS + pool.WARMUP_DAYS)).strftime("%Y-%m-%d"),
                             d.strftime("%Y-%m-%d"), keep_from=(d - pd.Timedelta(days=pool.RECENT_DAYS)).strftime("%Y-%m-%d"))
    y, y2 = pd.Timestamp("2017-01-01"), pd.Timestamp("2020-01-01")
    V, _ = pool.build_window(store, cfg, uni, (y - pd.Timedelta(days=pool.WARMUP_DAYS)).strftime("%Y-%m-%d"),
                             (y2 + pd.Timedelta(days=pool._lookahead(cfg))).strftime("%Y-%m-%d"),
                             keep_from=y.strftime("%Y-%m-%d"), keep_to=y2.strftime("%Y-%m-%d"))
    for col in ("close", "breadth25", "sector_mom20", "rs_sector20"):
        a = P[col].loc[d]
        b = V[col].loc[d].reindex(a.index)
        np.testing.assert_allclose(a.to_numpy("float64"), b.to_numpy("float64"), rtol=0, atol=1e-6, equal_nan=True, err_msg=col)
