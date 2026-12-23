"""§167 の続き（短期の AI を S株で回したら）の確かめ: autotrade の本番の設定と同じこと、3つのモデルの平均、読み方の文。"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from research import short_167 as B
from research import slow_167 as S


def test_rule_and_model_match_autotrade_production():
    c = yaml.safe_load((Path(B.ROOT) / "autotrade/config.yaml").read_text())
    s, r = c["strategy"], B.BASE
    assert (r.n, r.every, r.keep, r.depth) == (s["n_hold"], s["rebalance_every"], s["keep_rank"], s["depth"])
    assert c["model"]["horizons"] == [B.H] and c["model"]["sample_every"] == B.EVERY and s["stop_loss"] == 0
    now = next(v for k, v in B.FORMS.items() if "autotrade" in k)
    assert (now.lot, now.cost, now.buy, now.even_cash) == (s["lot"], s["cost"], "same_open", False)
    assert B.FORMS[B.MAIN].lot == 1 and B.FORMS[B.MAIN].buy == "next_open" and B.FORMS[B.MAIN].cost == 0.001


def test_score_is_the_mean_of_three_models_on_different_training_days(monkeypatch):
    seen = []

    def fake(d, m, target, H, y0, y1, seed, every):
        seen.append((target, H, seed, every))
        return np.full(4, float(seed), "float32")
    monkeypatch.setattr(S, "walk_forward", fake)
    monkeypatch.setattr(S, "to_wide", lambda d, v, m: v)
    assert (B.model_score({}, None, 2, 2019, 2026) == 7.0).all()            # 種 6・7・8 の平均
    assert [x[2] % 3 for x in seen] == [0, 1, 2] and {x[:2] + x[3:] for x in seen} == {("y5", 5, 3)}


def test_dropping_a_feature_equals_a_table_without_it():
    """drop を付けた学習は、その列の中身を変えても同じ点数になる（その列を見ていない）。名前のまちがいは止める。"""
    from tests.test_slow_167 import _market
    m = _market(T=700, N=60)[2]
    rng = np.random.default_rng(0)
    ii, jj = (x.ravel().astype("int32") for x in np.indices((700, 60)))
    X = rng.random((len(ii), 3)).astype("float32")
    d = dict(X=X, names=["a", "b", "earn_surprise"], ii=ii, jj=jj, elig=np.ones(len(ii), bool), y5=(0.5 * X[:, 1] + 0.5 * X[:, 2]).astype("float32"))
    y = int(m.cal[-1].year)
    a = B.model_score(d, m, 0, y, y, drop=("earn_surprise",))
    full = B.model_score(d, m, 0, y, y)
    d["X"] = np.column_stack([X[:, :2], rng.random(len(ii)).astype("float32")])
    np.testing.assert_array_equal(a, B.model_score(d, m, 0, y, y, drop=("earn_surprise",)))
    assert np.isfinite(a).any() and not np.array_equal(a, full, equal_nan=True)
    with pytest.raises(ValueError, match="earn_surprize"):
        B.model_score(d, m, 0, y, y, drop=("earn_surprize",))


def test_swapped_values_are_used_only_when_scoring():
    """swap は点を付ける行だけに効く: 同じ値なら元と完全に同じ点数、変えた行だけ点数が変わり、表そのものは元に戻る。"""
    from tests.test_slow_167 import _market
    m = _market(T=900, N=60)[2]
    rng = np.random.default_rng(0)
    ii, jj = (x.ravel().astype("int32") for x in np.indices((900, 60)))
    X = rng.random((len(ii), 3)).astype("float32")
    d = dict(X=X.copy(), names=["a", "b", "earn_surprise"], ii=ii, jj=jj, elig=np.ones(len(ii), bool), y5=(0.5 * X[:, 1] + 0.5 * X[:, 2]).astype("float32"))
    y1 = int(m.cal[-1].year)
    y0 = y1 - 1
    full = B.model_score(d, m, 0, y0, y1)
    assert len(set(m.cal.year[np.isfinite(full).any(axis=1)])) == 2                       # 2年分に点が付いている（翌年の学習に、差し替えた値が混ざらないことも見る）
    np.testing.assert_array_equal(full, B.model_score(d, m, 0, y0, y1, swap={"earn_surprise": X[:, 2]}))
    hide = np.zeros(len(ii), bool)
    hide[(jj == 3) & (ii >= 300)] = True
    a = B.model_score(d, m, 0, y0, y1, swap={"earn_surprise": np.where(hide, np.nan, X[:, 2]).astype("float32")})
    same = np.delete(np.arange(60), 3)
    np.testing.assert_array_equal(a[:, same], full[:, same])
    assert (a[:, 3] != full[:, 3])[np.isfinite(full[:, 3])].mean() > 0.5
    np.testing.assert_array_equal(d["X"], X)


def test_tax_is_paid_once_at_the_end():
    v = pd.Series([1.0, 2.0], index=[pd.Timestamp("2019-01-04"), pd.Timestamp("2019-01-04") + pd.Timedelta(days=round(365.25 * 4))])
    assert abs(B.taxed_once(v) - ((1 + 0.79685) ** 0.25 - 1)) < 1e-4
    assert B.taxed_once(1 / v) < 0


def test_reading_follows_the_lines_written_before_the_run():
    mo = [[str(p), 0.01] for p in pd.period_range("2019-01", "2020-12", freq="M")]

    def sets(tax):
        row = lambda f: dict(form=f, k=0, offset=0, cagr=tax + .03, after_tax=tax, dd=-.3, turnover=30., per_reb=3., month=mo)  # noqa: E731
        ix = {"S&P500（円建て・配当込み）": dict(cagr=.22, taxed=.20, dd=-.3, month=mo), "TOPIX（1306、配当込み）": dict(cagr=.15, taxed=.13, dd=-.3, month=mo)}
        return [dict(k=0, start="2019-01-04", end="2020-12-30", names=["a"] * 39, ew=mo, index=ix, rows=[row(f) for f in B.FORMS])]
    assert "NISA の S&P500 も上回る" in B.table(sets(.23))
    assert "NISA の S&P500 には届かない" in B.table(sets(.21))
    assert "特定口座の S&P500 に届かない" in B.table(sets(.19))
