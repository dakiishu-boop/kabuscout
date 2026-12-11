"""先読みがないこと。
- 特徴量・戦略の判定: ある日より後の株価を書き換えても、その日までの値が変わらない
- ラベル（トリプルバリア）: 翌日の寄付から数えた保有期間の値だけを使う（シグナル日以前と、期間より後の値は結果に影響しない）"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kabuscout import indicators, learner, strategies

PROXY = "^N225"
T = 260  # この日（0始まり）までの値が変わらないことを確かめる


def _future_changed(panel, t):
    rng = np.random.default_rng(7)
    out = {}
    for k, v in panel.items():
        v = v.copy()
        noise = rng.uniform(0.5, 1.5, size=v.iloc[t + 1:].shape)
        v.iloc[t + 1:] = v.iloc[t + 1:].to_numpy() * noise
        out[k] = v
    return out


def _same_until(a: pd.DataFrame, b: pd.DataFrame, t: int) -> bool:
    x, y = a.iloc[: t + 1].to_numpy(dtype="float64"), b.iloc[: t + 1].to_numpy(dtype="float64")
    return np.allclose(x, y, equal_nan=True, rtol=1e-9, atol=1e-9)


def test_features_do_not_use_future_prices(panel):
    sectors = pd.Series({"1001": "A", "1002": "A", "1003": "B", "1004": "B"})
    a = indicators.compute(panel, PROXY, sectors)
    b = indicators.compute(_future_changed(panel, T), PROXY, sectors)
    names = [k for k in dict.fromkeys(indicators.FEATURES + indicators.CANDIDATE_FEATURES + indicators.RAW_FIELDS) if k in a]
    assert len(names) > 60
    changed = [k for k in names if not _same_until(a[k], b[k], T)]
    assert not changed, f"未来の株価で値が変わった特徴量: {changed}"
    # 書き換えが効いていること（未来の値そのものは変わる）
    assert not np.allclose(a["close"].iloc[T + 1:].to_numpy(), b["close"].iloc[T + 1:].to_numpy())


def _with_event_fields(ind: dict) -> dict:
    """決算・適時開示・配当などの値（株価以外）は「何も起きていない」として空欄で足す（株価からの判定だけを確かめる）。"""
    src = Path(strategies.__file__).read_text()
    like = ind["close"]
    for key in set(re.findall(r'i\["(\w+)"\]', src)):
        if key not in ind:
            ind[key] = like * np.nan
    return ind


def test_signals_do_not_use_future_prices(panel):
    a = _with_event_fields(indicators.compute(panel, PROXY))
    b = _with_event_fields(indicators.compute(_future_changed(panel, T), PROXY))
    mask = a["close"].notna()
    sa = strategies.detect_all(a, mask, strategies.loose_params())
    sb = strategies.detect_all(b, mask, strategies.loose_params())
    assert sum(int(v.iloc[: T + 1].to_numpy().sum()) for v in sa.values()) > 0, "判定が1件も出ないと確かめにならない"
    for k in sa:
        assert (sa[k].iloc[: T + 1] == sb[k].iloc[: T + 1]).all().all(), f"{k} の判定が未来の株価で変わった"


# ---------------------------------------------------------------- ラベル
H = 5


def _ind(n=20, price=1000.0):
    idx = pd.bdate_range("2025-01-06", periods=n)
    f = lambda: pd.DataFrame({"X": np.full(n, price)}, index=idx)
    return {"open": f(), "high": f() + 5, "low": f() - 5, "close": f()}


def _label(ind, ti, atr=10.0, tp=2.0, sl=1.0, h=H, stop="intraday"):
    cfg = {"labeling": dict(horizon_days=h, tp_atr=tp, sl_atr=sl, stop_mode=stop)}
    df = pd.DataFrame({"_ti": [ti], "_ci": [0], "atr": [atr]})
    return learner.label(ind, df, cfg).iloc[0]


def test_label_ignores_signal_day_and_after_horizon():
    ti = 3
    base = _label(_ind(), ti)
    ind = _ind()
    for k in ("open", "high", "low", "close"):   # シグナル日とその前の値を大きく変える
        ind[k].iloc[: ti + 1] *= 3
    ind["high"].iloc[ti + 1 + H:] = 99999       # 保有期間より後に利確ラインを大きく超える
    ind["low"].iloc[ti + 1 + H:] = 1
    got = _label(ind, ti)
    for k in ("entry", "label", "ret", "exit_days", "complete"):
        assert got[k] == base[k], k


def test_label_entry_is_next_day_open():
    ind = _ind()
    ind["open"].iloc[4] = 1100.0
    r = _label(ind, 3)
    assert r["entry"] == 1100.0
    assert r["tp"] == 1100.0 + 2 * 10 and r["sl"] == 1100.0 - 10


def test_label_hand_cases():
    # 1日目に利確ライン（1000+20）に届く → 利確・ret=+2%
    ind = _ind(); ind["high"].iloc[4] = 1025
    r = _label(ind, 3)
    assert (r["label"], r["exit_days"], r["complete"]) == (1, 1, True) and r["ret"] == pytest.approx(0.02)
    # 2日目に窓を開けて損切ライン（990）を下回って始まる → 寄付で約定し、さらに1ティック（1円）不利
    ind = _ind(); ind["open"].iloc[5] = 980; ind["low"].iloc[5] = 975
    r = _label(ind, 3)
    assert (r["label"], r["exit_days"]) == (0, 2) and r["ret"] == pytest.approx((980 - 1) / 1000 - 1)
    # 同じ日に両方に触れたら損切（保守的）
    ind = _ind(); ind["high"].iloc[4] = 1030; ind["low"].iloc[4] = 985
    r = _label(ind, 3)
    assert (r["label"], r["exit_days"]) == (0, 1) and r["ret"] == pytest.approx((990 - 1) / 1000 - 1)
    # どちらにも届かなければ H 日目の終値
    ind = _ind(); ind["close"].iloc[3 + H] = 1007
    r = _label(ind, 3)
    assert (r["label"], r["exit_days"]) == (0, H) and r["ret"] == pytest.approx(0.007)
    # 保有期間の分の株価がまだ無ければ未確定
    r = _label(_ind(n=6), 3)
    assert not r["complete"]


def test_label_close_stop_sells_next_open():
    # stop="close": 1日目の終値が損切ラインを割る → 2日目の寄付で売る（滑りなし）
    ind = _ind(); ind["close"].iloc[4] = 985; ind["low"].iloc[4] = 984; ind["open"].iloc[5] = 983
    r = _label(ind, 3, stop="close")
    assert (r["label"], r["exit_days"]) == (0, 2) and r["ret"] == pytest.approx(983 / 1000 - 1)


def test_model_earnings_features_ignore_future_announcements():
    """AI のモデルに入る決算の特徴量は、ある日より後の決算発表（日付）を足しても、その日までの値が変わらない。
    earn_to_next は後から分かった発表日を使うので、モデルからは外してある（ジャーナル §73）"""
    from kabuscout import earnings
    idx = pd.bdate_range("2024-01-01", periods=300)
    cols = ["1001", "1002"]
    rng = np.random.default_rng(3)
    close = pd.DataFrame(1000 * np.exp(np.cumsum(rng.normal(0, 0.01, (300, 2)), 0)), index=idx, columns=cols)
    volume = pd.DataFrame(rng.integers(1000, 5000, (300, 2)).astype(float), index=idx, columns=cols)
    mkt = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, 300))), index=idx)
    ev = pd.DataFrame({"code": ["1001", "1002"], "date": [idx[50], idx[120]], "surprise": [5.0, -3.0]})
    later = pd.concat([ev, pd.DataFrame({"code": ["1001", "1002"], "date": [idx[T + 20], idx[T + 30]],
                                         "surprise": [1.0, 2.0]})], ignore_index=True)
    a = earnings.wide_features(ev, close, volume, mkt)
    b = earnings.wide_features(later, close, volume, mkt)
    used = [k for k in earnings.EARN_FEATURES if k in learner.MODEL_FEATURES]
    assert used and "earn_to_next" not in learner.MODEL_FEATURES
    changed = [k for k in used if not _same_until(a[k], b[k], T)]
    assert not changed, f"後の決算発表で値が変わった、モデルの特徴量: {changed}"
    assert not _same_until(a["earn_to_next"], b["earn_to_next"], T)  # 外した理由（先読み）が今も本当であること


# ---------------------------------------------------------------- 通しの as-of のテスト（ユーザーの指示 2026-12-09、提案まとめの C）
# 上のテストは作り物の表を indicators.compute に直接渡すので、その前の data.clean_panel（異常値の足を消す）と
# pool.build_window（銘柄の絞り込み・市場全体の平均）を通らない。実際の先読みはこの2か所で見つかった（§127・§129）。
# ここでは保存した株価から本番と同じ入口（PriceStore → load_panel → clean_panel → build_window → indicators）で通して回し、
# ある日より後の株価だけを書き換えても、その日までの特徴量が変わらないことを確かめる。

def _store_world(cfg, future: str):
    """2014〜2020 の作り物の株価を保存する。銘柄 1003 は D の日に3倍に跳ねる。
    future="stay": その後も3倍のまま（本当の値動き）／"back": 翌日に元に戻る（記録ミスに見える）。D より後は乱数でも書き換える。"""
    from kabuscout import data, db
    rng = np.random.default_rng(5)
    ix = pd.bdate_range("2014-01-01", "2020-03-31")
    codes = [str(1000 + i) for i in range(10)] + [PROXY]
    c = pd.DataFrame(1000 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (len(ix), len(codes))), axis=0)), index=ix, columns=codes)
    d = ix.get_loc(pd.Timestamp(AS_OF))
    c.iloc[d:, 3] *= 3
    if future == "back":
        c.iloc[d + 1:, 3] /= 3
        c.iloc[d + 1:] *= np.random.default_rng(9).uniform(0.7, 1.3, size=c.iloc[d + 1:].shape)
    v = pd.DataFrame(3e5, index=ix, columns=codes)
    data.PriceStore(cfg["data"]["price_dir"]).save(dict(open=c, high=c * 1.01, low=c * 0.99, close=c, volume=v))
    con = db.connect(cfg["data"]["db_path"])
    uni = pd.DataFrame(dict(code=codes[:-1], name=codes[:-1], sector33=list("AABBCCABCA"), market="プライム"))
    uni.to_sql("universe", con, if_exists="replace", index=False)
    return data.PriceStore(cfg["data"]["price_dir"]), uni


AS_OF = "2018-06-01"


def test_whole_path_from_saved_prices_does_not_use_the_future(tmp_path):
    """保存した株価 → clean_panel → pool.build_window → indicators を通しで回す。AS_OF より後の株価だけが違う2つの世界で、
    AS_OF までの特徴量（市場全体・業種の平均を含む）が同じ。前の clean_panel（前後1週間の中央値）では、AS_OF の跳ねを
    「後も高いままなら残す・すぐ戻るなら消す」と先の日で決めていたので、ここで失敗する。"""
    from kabuscout import pool
    from tests.conftest import make_cfg
    out = []
    for future in ("stay", "back"):
        cfg = make_cfg(tmp_path / future)
        store, uni = _store_world(cfg, future)
        ind, _ = pool.build_window(store, cfg, uni, "2016-01-01", "2020-03-31")
        out.append(ind)
    a, b = out
    t = a["close"].index.get_loc(pd.Timestamp(AS_OF))
    names = [k for k in dict.fromkeys(indicators.FEATURES + indicators.CANDIDATE_FEATURES + indicators.RAW_FIELDS
                                      + ["breadth25", "sector_mom20", "rs_sector20", "px_actual", "turnover"]) if k in a]
    assert len(names) > 60
    changed = [k for k in names if not _same_until(a[k], b[k], t)]
    assert not changed, f"先の日の株価で、{AS_OF} までの値が変わった特徴量: {changed}"
    # 書き換えが効いていること（先の日の値そのものは違う）
    assert not np.allclose(a["close"].iloc[t + 1:].to_numpy(dtype="float64"), b["close"].iloc[t + 1:].to_numpy(dtype="float64"), equal_nan=True)
