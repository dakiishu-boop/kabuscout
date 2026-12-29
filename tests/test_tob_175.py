"""§175（買収の発表の後の株は、買わない方がよいか）の道具の確かめ: 4つの組の分け方がその晩に分かることだけで決まること、
買えない日を除くこと、平均と幅、最後まで持ったときの騰落、読み方、少ない会社の平均を出さないこと。"""
import numpy as np
import pandas as pd
import pytest

from research import tob_175 as T

CAL = pd.bdate_range("2024-03-01", periods=420)
CODES = ["1001", "1002", "1003", "1004", "1005"]
at = lambda d: int(CAL.searchsorted(pd.Timestamp(d)))  # noqa: E731


def _px(seed=0):
    """1001 = 発表の次の日に +30% で止まる、1002 = 発表があっても動き続ける、1003 = 発表なしで +20% の後に止まる、1004 = ふつう、1005 = 売買が少ない。"""
    rng = np.random.default_rng(seed)
    c = 1000 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(CAL), 5)), axis=0))
    k = at("2024-10-02")
    c[k:, 0] = c[k - 1, 0] * 1.30 * (1 + rng.uniform(-0.002, 0.002, len(CAL) - k))
    c[k:, 2] = c[k - 1, 2] * 1.20 * (1 + rng.uniform(-0.002, 0.002, len(CAL) - k))
    o, v = c * 1.001, np.full(c.shape, 1e6)
    v[:, 4] = 1e3
    return {n: pd.DataFrame(x, CAL, CODES) for n, x in dict(open=o, high=c * 1.004, low=c * 0.996, close=c, volume=v).items()}


def _td(rows=(("2024-10-01 16:00", "1001", "tob_target"), ("2024-10-01 16:00", "1002", "tob_target"))):
    return pd.DataFrame([dict(pubdate=pd.Timestamp(d), code=c, events=e) for d, c, e in rows])


def _market(px):
    one = pd.DataFrame(1.0, CAL, CODES)
    return T.market(px, one, one * 0)


def test_the_four_cells_use_only_what_was_known_that_night():
    px, i0, i1 = _px(), at("2024-08-28"), at("2025-07-01")
    g = T.cells(_market(px), _td(), i0, i1)
    k = at("2024-10-02")
    assert not (g["a"] | g["b"])[:k - 1].any()                                      # 発表の前の晩は、まだどちらでもない
    assert g["b"][k - 1:k + 5, 0].all() and g["a"][k + 5:k + 120, 0].all() and not g["a"][:k + 5, 0].any()  # 跳ねてから5営業日たって、止まったと分かる
    assert g["b"][k + 120:i1, 0].all()                                              # 跳ねから120営業日より後は「止まった」に数えない（§174 で決めた形のまま）
    assert g["b"][k - 1:i1, 1].sum() + g["a"][:, 1].sum() == i1 - k + 1 and g["b"][:, 1].sum() > 150        # 発表の後も動く会社
    assert g["c"][k + 5:k + 120, 2].all() and not (g["a"] | g["b"])[:, 2].any()
    assert g["z"][i0:i1, 3].sum() + g["c"][i0:i1, 3].sum() == i1 - i0 and not sum(x[:, 4] for x in g.values()).any()     # 売買の少ない会社は入らない
    assert (sum(x.astype(int) for x in g.values()) <= 1).all() and not sum(x[i1:].astype(int) for x in g.values()).any()
    later = {n: x.copy() for n, x in px.items()}
    for x in later.values():
        x.iloc[k + 40:] *= 3.0                                                      # 後の値段を変えても、前の晩の分け方は変わらない
    h = T.cells(_market(later), _td(), i0, i1)
    for n in g:
        np.testing.assert_array_equal(g[n][:k + 39], h[n][:k + 39], err_msg=n)
    end = _td((("2024-10-01 16:00", "1001", "tob_target"), ("2024-12-02 16:00", "1001", "tob_end")))
    assert not T.cells(_market(px), end, i0, i1)["a"][at("2024-12-02"):, 0].any()   # 不成立・撤回の後は、印が消える


def test_a_locked_day_cannot_be_bought_but_a_quiet_day_can():
    px, k = _px(), at("2024-11-01")
    for n in ("open", "high", "low"):
        px[n].iloc[k, 0] = px["close"].iloc[k, 0]                                   # 値幅が無いが、ほとんど動いていない日
        px[n].iloc[k, 3] = px["close"].iloc[k - 1, 3] * 1.15                        # 値幅の無いまま +15%（ストップ高の張り付き）
    px["close"].iloc[k, 3] = px["close"].iloc[k - 1, 3] * 1.15
    px["open"].iloc[k + 5, 3] = np.nan                                              # 寄らなかった日
    g = T.cells(_market(px), _td(), at("2024-08-28"), at("2025-07-01"))
    on = sum(x.astype(int) for x in g.values()).astype(bool)
    assert on[k - 1, 0] and not on[k - 1, 3] and not on[k + 4, 3] and on[k + 1, 3]


def test_average_is_by_night_and_the_width_comes_from_firms_and_months():
    x = np.zeros((40, 6), bool)
    x[:20, :2], x[20:, :] = True, True
    r = np.zeros((40, 6))
    r[:20, 0], r[20:, 5] = 0.02, 0.06
    y = T.nightly(x, r)
    assert y[:20] == pytest.approx(0.01) and y[20:] == pytest.approx(0.01)
    mo = np.array([f"m{i // 10}" for i in range(40)])
    s = T.spread(x, r, mo)
    assert s["mean"] == pytest.approx(0.01) and s["month"] == pytest.approx([0.01, 0.01])                  # どの月も同じ平均なら、月の幅は0
    assert s["lo"] == pytest.approx(s["firm"][0]) and s["firm"][0] < 0.01 < s["firm"][1] == pytest.approx(s["hi"])
    flat = T.spread(x, np.full((40, 6), 0.003), mo)
    assert flat["lo"] == pytest.approx(0.003) == flat["hi"]
    x[5] = False
    assert np.isnan(T.nightly(x, r)[5]) and T.spread(x, r, mo)["mean"] == pytest.approx(0.01)


def test_few_firms_give_counts_only_and_outliers_are_counted():
    x, r, mo = np.ones((10, 4), bool), np.full((10, 4), 0.001), np.array(["m"] * 5 + ["n"] * 5)
    s = T.summary(x, r, mo, np.array([True, False, False, False]))
    assert s == dict(firms=4, firms_gone=1, nights=10, firm_nights=40)
    x, r = np.ones((10, 8), bool), np.full((10, 8), 0.001)
    r[3, 2] = 0.9
    s = T.summary(x, r, mo, np.arange(8) < 5)
    assert s["big"] == 1 and s["up5_firms"] == 1 and s["mean"] == pytest.approx(0.001 + 0.899 / 80) and s["without_big"]["mean"] == pytest.approx(0.001)
    assert s["mean_listed"] is None and s["mean_gone"] == pytest.approx(0.001 + 0.899 / 50) and s["median"] == pytest.approx(0.001)
    r[4, 4] = np.nan
    with pytest.raises(RuntimeError):
        T.summary(x, r, mo, np.arange(8) < 5)


def test_reading_follows_the_written_rule():
    assert T.LINE == pytest.approx(0.0025) and T.LINE0 == pytest.approx(0.0010)
    s = dict(firms=80, lo=-0.001, hi=0.002)
    assert T.read(s) == "外す方がよい" and T.read(s, T.LINE0) == "はっきりしない"
    assert T.read(dict(s, hi=0.004)) == "はっきりしない" and T.read(dict(s, lo=0.003, hi=0.004)) == "持っていても悪くない"
    assert T.read(dict(s, firms=29)) == "数が足りないので言えない"
    assert T.verdict(dict(s, without_big=dict(lo=-0.001, hi=0.0021))) == "外す方がよい"
    assert T.verdict(dict(s, without_big=dict(lo=-0.001, hi=0.0040))) == "はっきりしない"


def test_holding_to_the_end_and_the_break_even_market():
    m = _market(_px())
    k, e = at("2024-10-02"), at("2025-01-10")
    m.o[k + 6, 0], m.c[e, 0], m.c[e + 1:, 0], m.seen[e + 1:, 0] = 1000.0, 1040.0, 1040.0, False
    m.div[:, 0] = 0.0
    m.div[k + 6, 0], m.div[k + 20, 0] = 50.0, 10.0                                  # 買った日が権利落ち日の配当は受け取れない
    i0, i1 = at("2024-08-28"), at("2025-07-01")
    g, tag = T.cells(m, _td(), i0, i1), T.D.banned(_td(), m, i0, i1)
    t = T.held(m, g["a"], tag)
    assert t[0, 0] == pytest.approx(0.05) and t[0, 1] == e - (k + 6)
    b = T.buckets(np.array([[0.2, 10], [0.05, 10], [0.0, 10], [0.01, 20], [-0.05, 10], [-0.3, 30]]))
    assert b["counts"] == [1, 1, 2, 1, 1] and b["days"] == 10 and T.buckets(np.zeros((4, 2))) == dict(firms=4)
    x = np.linspace(-0.02, 0.03, 50)
    q = T.even(0.0005 + 0.1 * x, x)
    assert q["a"] == pytest.approx(0.0005) and q["b"] == pytest.approx(0.1)
    assert q["even_none"] == pytest.approx(0.0009 / 0.9 * 50) and q["even_edge"] == pytest.approx(-0.0006 / 0.9 * 50)
    assert q["down"]["nights"] + q["up"]["nights"] == 50 and q["down"]["y"] > q["down"]["x"]
