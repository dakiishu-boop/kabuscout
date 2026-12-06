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


def _toy(cfg, n_days=60, per_day=60, seed=0, spec=False):
    """学習に足りる大きさの作り物の候補表（特徴量はランダム、結果は一部の特徴量に依存）。"""
    from kabuscout import learner
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-05", periods=n_days)
    n = n_days * per_day
    df = pd.DataFrame({f: rng.normal(size=n) for f in learner.model_features(cfg)})
    df["date"] = np.repeat(days, per_day)
    df["code"] = np.tile([str(1000 + k) for k in range(per_day)], n_days)
    df["ret_plan"] = 0.02 * df.iloc[:, 0] + rng.normal(scale=0.05, size=n)
    df["label"] = (df["ret_plan"] > 0).astype(int)
    if spec:
        df["s_earnings_drift"] = (rng.random(n) < 0.4).astype(int)
    return df


def _small(cfg):
    cfg["learning"]["model_params"] = dict(learning_rate=0.1, max_iter=20, max_leaf_nodes=7, min_samples_leaf=50)
    return cfg


def test_ensemble_equals_production_three_seeds(cfg):
    from kabuscout import learner
    cfg = _small(cfg)
    tr, te = _toy(cfg, seed=1), _toy(cfg, n_days=10, seed=2)
    parts = [dsn.year_parts(tr, te, cfg, s) for s in (0, 1, 2)]
    got = dsn.ensemble(parts)
    win, sc = learner.predict(learner.fit_models(tr, cfg, seeds=3, specialists_=[]), te)
    assert np.allclose(got["prob"].to_numpy(), sc)
    assert np.allclose(got["win_prob"].to_numpy(), win)


def test_ensemble_with_specialist(cfg, monkeypatch):
    from kabuscout import learner
    cfg = _small(cfg)
    cfg["learning"]["specialists"] = ["earnings_drift"]
    monkeypatch.setattr(learner, "SPECIALIST_MIN", 500)
    tr, te = _toy(cfg, per_day=100, seed=1, spec=True), _toy(cfg, n_days=10, seed=2, spec=True)  # 専門モデルの学習に2,000行以上要る（learner._usable）
    parts = [dsn.year_parts(tr, te, cfg, s) for s in (0, 1, 2)]
    assert "sp_earnings_drift_win" in parts[0]
    got = dsn.ensemble(parts)
    win, sc = learner.predict(learner.fit_models(tr, cfg, seeds=3), te)
    assert np.allclose(got["prob"].to_numpy(), sc)


def _ix(start="2018-12-01", end="2021-02-01"):
    d = pd.bdate_range(start, end)
    t = (d - pd.Timestamp("2019-01-01")).days / 365.25
    return pd.DataFrame({"spx_tr": 2 ** (t / 2), "acwi": 1.0, "usdjpy": 1.0}, index=d)


def test_index_cagr_tax():
    cal = pd.bdate_range("2019-01-01", "2021-01-01")
    s, e = cal[0], cal[-1]
    assert dsn.index_cagr(_ix(), cal, s, e, tax=None) == pytest.approx(np.sqrt(2) - 1, abs=2e-3)
    assert dsn.index_cagr(_ix(), cal, s, e, tax=0.20315) == pytest.approx(np.sqrt(1 + 0.79685) - 1, abs=2e-3)


def test_index_cagr_refuses_short_series():
    cal = pd.bdate_range("2019-01-01", "2021-01-01")
    with pytest.raises(ValueError):
        dsn.index_cagr(_ix(start="2019-03-01"), cal, cal[0], cal[-1], tax=None)


def test_run_dayset_skips_done(tmp_path, monkeypatch):
    for g in range(len(dsn.GROUPS)):
        (tmp_path / f"r_j0_g{g}.json").write_text("{}")
    calls = []
    monkeypatch.setattr(dsn, "seed_parts", lambda *a, **k: calls.append(1))
    out = dsn.run_dayset(0, out=tmp_path)
    assert calls == []
    assert len(out) == len(dsn.GROUPS)


def test_atomic_write(tmp_path):
    p = tmp_path / "r_j0_g0.json"
    with pytest.raises(TypeError):
        dsn.write_json(p, {"x": object()})
    assert not p.exists()
    assert list(tmp_path.iterdir()) == []


def _res(n_day, n_grp=5, gap=-0.08, gap_sd=0.01, dd=-0.20, dd_sd=0.02, line=0.468, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for j in range(n_day):
        for g in range(n_grp):
            gp, d = gap + rng.normal() * gap_sd, dd + rng.normal() * dd_sd
            out.append(dict(j=j, g=g, fp="a", fp_end="a", gap=gp, max_dd=d, line=line, beats=gp > 0, within=-d < line))
    return out


def test_judge_early_pass():
    assert dsn.judge(_res(10), line=0.468, n_stage=50)["verdict"] == "pass_early"


def test_judge_early_continue_on_one_flip():
    r = _res(10)
    r[7].update(gap=0.01, beats=True)
    assert dsn.judge(r, line=0.468, n_stage=50)["verdict"] == "continue"


def test_judge_early_continue_on_thin_margin():
    r = _res(10, gap=-0.025, gap_sd=0.01)  # 全部負けでも、平均が σ の3倍に届かない
    for x in r:
        x.update(gap=min(x["gap"], -1e-4), beats=False)
    j = dsn.judge(r, line=0.468, n_stage=50)
    assert j["z_gap"] < 3 and j["verdict"] == "continue"


def test_judge_100():
    r = _res(20)
    for x in r[:6]:
        x.update(gap=0.01, beats=True)
    assert dsn.judge(r, line=0.468, n_stage=100)["verdict"] == "fail"  # 94/100
    r[5].update(gap=-0.01, beats=False)
    assert dsn.judge(r, line=0.468, n_stage=100)["verdict"] == "pass"  # 95/100


def test_judge_drops_changed_fingerprint():
    r = _res(10)
    r[3]["fp_end"] = "b"
    j = dsn.judge(r, line=0.468, n_stage=50)
    assert j["excluded_fp"] == 1 and j["n"] == 49


def test_report_renders():
    base = [dict(g=g, gap=-0.07, max_dd=-0.19, after_tax=0.12) for g in range(5)]
    r = [dict(x, after_tax=0.11) for x in _res(10)]
    txt = dsn.report(dsn.judge(r, line=0.468, n_stage=50, base=base))
    assert "pass_early" in txt and "ρ" in txt and "基準" in txt


# ---- 最後の見直しで見つかった点（§115）
def test_index_cagr_refuses_end_past_index():
    cal = pd.bdate_range("2019-01-01", "2021-01-01")
    with pytest.raises(ValueError):  # 指数は 2020-12-28 まで。口座の最後の日 2021-01-01 は覆えない
        dsn.index_cagr(_ix(end="2020-12-28"), cal, cal[0], cal[-1], tax=None)


def test_index_end_is_first_jp_day_after_last_us_close():
    cal = pd.bdate_range("2019-01-01", "2021-01-01")
    assert dsn.index_end(_ix(end="2020-12-28"), cal) == pd.Timestamp("2020-12-29")
    assert dsn.index_end(_ix(), cal) == cal[-1]


def test_fingerprint_ignores_forecast(tmp_path):
    import sqlite3
    d = tmp_path / "data"
    (d / "prices").mkdir(parents=True)
    pd.DataFrame({"a": [1.0]}).to_parquet(d / "prices/close.parquet")
    pd.DataFrame({"a": [1.0]}).to_parquet(d / "forecast.parquet")
    (d / "strategy_params.json").write_text("{}")
    (tmp_path / "config.yaml").write_text("x: 1")
    with sqlite3.connect(d / "kabuscout.db") as con:
        con.execute("CREATE TABLE universe (code TEXT, sector33 TEXT)")
    a = dsn.fingerprint(tmp_path)
    pd.DataFrame({"a": [2.0]}).to_parquet(d / "forecast.parquet")
    assert dsn.fingerprint(tmp_path) == a
    pd.DataFrame({"a": [2.0]}).to_parquet(d / "prices/close.parquet")
    assert dsn.fingerprint(tmp_path) != a


def test_add_frozen_never_changes_a_key(tmp_path):
    out = tmp_path / "frozen.json"
    dsn.freeze(out, dict(line=0.468, fp="old"))
    dsn.add_frozen(out, "fp_data", "new")
    assert json.loads(out.read_text()) == dict(line=0.468, fp="old", fp_data="new")
    with pytest.raises(ValueError):
        dsn.add_frozen(out, "line", 0.5)


def test_judge_excludes_runs_off_reference_fingerprint():
    r = _res(10)
    r[3].update(fp="b", fp_end="b")
    j = dsn.judge(r, line=0.468, n_stage=50, fp_ref="a")
    assert j["excluded_fp"] == 1 and j["verdict"] == "continue"  # 50回そろわないので止めない


def test_judge_incomplete_grid():
    assert dsn.judge(_res(6), line=0.468, n_stage=50)["verdict"] == "incomplete"
    assert dsn.judge(_res(15), line=0.468, n_stage=100)["verdict"] == "incomplete"


def test_account_clears_close_cache(cfg, monkeypatch):
    from kabuscout import backtest
    backtest._CLOSE.update(key="old", close=None)
    seen = {}

    def fake_sim(p, cal, cfg, pick):
        seen["cache"] = dict(backtest._CLOSE)
        eq = pd.Series([1e6, 1.1e6], index=pd.to_datetime(["2019-01-04", "2019-12-30"]))
        return dict(equity=eq, trades=pd.DataFrame(), exposure=pd.Series(dtype=float))
    monkeypatch.setattr(backtest, "simulate", fake_sim)
    dsn.account_2019(cfg, pd.DataFrame({"date": pd.to_datetime(["2019-01-04"])}), pd.bdate_range("2019-01-01", "2019-12-31"))
    assert seen["cache"] == {}
