"""市場全体・業種の平均（breadth25・sector_mom20・rs_sector20）が、本番の経路（その日までの約800日）と
検証の経路（build_full の3年ごとの区切り）で同じ値になる（§127、ユーザーの決定 2026-12-08）。
前は「期間のどこかで一度でも売買代金の基準を満たした銘柄」を平均に入れていたので、検証の表では後で基準を満たす銘柄
（その日にはまだ小さい銘柄）が平均に入る先読みがあった（2008年以降の月末 251 日で平均 229 銘柄）。"""
import numpy as np
import pandas as pd
import pytest

from kabuscout import data, db, pool
from kabuscout.indicators import compute

THREE = ["breadth25", "sector_mom20", "rs_sector20"]
LATE = "1009"  # 2018-07 までは売買代金が基準未満、その後に基準を満たす銘柄


@pytest.fixture
def world(cfg):
    rng = np.random.default_rng(1)
    ix = pd.bdate_range("2013-01-01", "2020-03-31")
    codes = [str(1000 + i) for i in range(12)] + ["^N225"]
    c = pd.DataFrame(1000 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, (len(ix), len(codes))), axis=0)), index=ix, columns=codes)
    v = pd.DataFrame(3e5, index=ix, columns=codes)
    v[LATE] = np.where(ix < pd.Timestamp("2018-07-02"), 1e3, 3e5)
    v["1010"] = np.where(ix < pd.Timestamp("2015-06-01"), 3e5, 1e3)   # 昔だけ基準を満たした銘柄
    data.PriceStore(cfg["data"]["price_dir"]).save(dict(open=c, high=c * 1.01, low=c * 0.99, close=c, volume=v))
    con = db.connect(cfg["data"]["db_path"])
    uni = pd.DataFrame(dict(code=codes[:-1], name=codes[:-1], sector33=["A", "A", "B", "B", "C", "C", "A", "B", "C", "A", "B", "C"],
                            market="プライム"))
    uni.to_sql("universe", con, if_exists="replace", index=False)
    return data.PriceStore(cfg["data"]["price_dir"]), uni


def _prod(store, cfg, uni, d):
    ind, _ = pool.build_window(store, cfg, uni, (d - pd.Timedelta(days=pool.RECENT_DAYS + pool.WARMUP_DAYS)).strftime("%Y-%m-%d"),
                               d.strftime("%Y-%m-%d"), keep_from=(d - pd.Timedelta(days=pool.RECENT_DAYS)).strftime("%Y-%m-%d"))
    return ind


def _verify(store, cfg, uni, y, y2):
    ind, _ = pool.build_window(store, cfg, uni, (y - pd.Timedelta(days=pool.WARMUP_DAYS)).strftime("%Y-%m-%d"),
                               (y2 + pd.Timedelta(days=pool._lookahead(cfg))).strftime("%Y-%m-%d"),
                               keep_from=y.strftime("%Y-%m-%d"), keep_to=y2.strftime("%Y-%m-%d"))
    return ind


@pytest.mark.parametrize("day", ["2017-01-04", "2017-11-30", "2018-03-30", "2019-06-28"])
def test_three_columns_match_between_prod_and_verify(world, cfg, day):
    store, uni = world
    d = pd.Timestamp(day)
    P, V = _prod(store, cfg, uni, d), _verify(store, cfg, uni, pd.Timestamp("2017-01-01"), pd.Timestamp("2020-01-01"))
    assert LATE in V["close"].columns  # 検証の区切りには、後で基準を満たす銘柄の列がある
    for col in THREE:
        a = P[col].loc[d]
        b = V[col].loc[d].reindex(a.index)
        np.testing.assert_allclose(a.to_numpy("float64"), b.to_numpy("float64"), rtol=0, atol=1e-6, equal_nan=True, err_msg=col)


def test_late_stock_is_left_out_until_it_meets_the_rule(world, cfg):
    """前の作り方（平均に期間の全銘柄）では、検証の表の値が後で基準を満たす銘柄の分だけ本番と違う。"""
    store, uni = world
    d = pd.Timestamp("2018-03-30")
    y, y2 = pd.Timestamp("2017-01-01"), pd.Timestamp("2020-01-01")
    panel = data.load_panel(store, start=(y - pd.Timedelta(days=pool.WARMUP_DAYS)).strftime("%Y-%m-%d"),
                            end=(y2 + pd.Timedelta(days=pool._lookahead(cfg))).strftime("%Y-%m-%d"),
                            codes=uni["code"].tolist() + ["^N225"])
    old = compute({k: v.astype("float32") for k, v in panel.items()}, "^N225", uni.set_index("code")["sector33"])
    new = _verify(store, cfg, uni, y, y2)
    prod = _prod(store, cfg, uni, d)
    assert LATE not in prod["close"].columns
    assert old["breadth25"].loc[d].iloc[0] != pytest.approx(prod["breadth25"].loc[d].iloc[0], abs=1e-6)  # 前は違った
    assert new["breadth25"].loc[d].iloc[0] == pytest.approx(prod["breadth25"].loc[d].iloc[0], abs=1e-6)  # 今は同じ
