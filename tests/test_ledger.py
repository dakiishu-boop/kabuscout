"""試行台帳（kabuscout/ledger.py）と、研究ループからの記録（research.py の _ledger_params・_ledger_plan）。"""
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from kabuscout import ledger, research


@pytest.fixture(autouse=True)
def _ledger_path(tmp_path, monkeypatch):
    monkeypatch.setenv("KABUSCOUT_TRIALS", str(tmp_path / "trials.jsonl"))
    monkeypatch.setenv("GITHUB_SHA", "abc123")
    ledger._COMMIT.clear()
    yield
    ledger._COMMIT.clear()


# ---------------------------------------------------------------- 簡易版の日次系列
def test_trade_steps_marks_to_market_daily_and_charges_cost_on_exit():
    # 約定 100、終値 102 → 101 → 105。2日目に決済（決済値 = 100×(1+0.03) = 103）
    st = ledger.trade_steps([100.0], [[102.0], [101.0], [105.0]], [2], [0.03], 0.002)
    assert st[0, 0] == pytest.approx(0.02)
    assert st[1, 0] == pytest.approx(103 / 102 - 1 - 0.002)
    assert np.isnan(st[2, 0])
    # 毎日の損益をつなぐと1取引の損益（コスト前）になる
    g = ledger.trade_steps([100.0], [[102.0], [101.0], [105.0]], [2], [0.03], 0.0)
    assert np.prod(1 + g[:2, 0]) - 1 == pytest.approx(0.03)


def test_trade_steps_fills_missing_closes_and_skips_bad_rows():
    st = ledger.trade_steps([100.0, np.nan], [[np.nan, 1.0], [110.0, 1.0]], [2, 1], [0.1, 0.0], 0.0)
    assert st[0, 0] == pytest.approx(0.0) and st[1, 0] == pytest.approx(0.1)
    assert np.isnan(st[:, 1]).all()


def test_daily_from_steps_averages_open_positions():
    steps = np.array([[0.01, -0.04], [0.02, np.nan]])
    d = ledger.daily_from_steps([1, 2], steps, 5)  # 取引A: 1・2日目、取引B: 2日目
    assert np.allclose(d, [0.0, 0.01, (0.02 - 0.04) / 2, 0.0, 0.0])
    assert np.allclose(ledger.daily_from_steps([4], np.array([[0.01], [0.02]]), 5), [0, 0, 0, 0, 0.01])


def test_series_stats_daily_annual_and_t():
    rng = np.random.default_rng(1)
    x = rng.normal(0.001, 0.01, 1000)
    st = ledger.series_stats(np.r_[0, 0, x, 0])  # 前後の何も無い日は切る
    sr = x.mean() / x.std(ddof=1)
    assert st["n_days"] == 1000
    assert st["sharpe_daily"] == pytest.approx(sr)
    assert st["sharpe_annual"] == pytest.approx(sr * np.sqrt(252))
    assert st["t_stat"] == pytest.approx(sr * np.sqrt(1000))


def test_series_stats_without_variation_is_none():
    assert ledger.series_stats(np.zeros(10))["sharpe_daily"] is None
    assert ledger.series_stats(np.r_[0.01, 0.01, 0.01])["sharpe_daily"] is None


# ---------------------------------------------------------------- 台帳の読み書き・N
def test_append_and_read_have_all_fields(tmp_path):
    st = dict(sharpe_daily=0.05, sharpe_annual=0.79, t_stat=3.1, n_days=4000)
    rows = [ledger.trial_row("pullback_25", {"run": 0.05}, ["2008-01-04", "2026-05-26"], 321, st, source="test")]
    assert ledger.append(rows) == 1
    back = ledger.read()
    assert len(back) == 1
    for f in ledger.FIELDS:
        assert f in back[0], f
    assert back[0]["git_commit"] == "abc123" and back[0]["verdict"] == "untested" and back[0]["failed_gate"] is None
    assert back[0]["params"] == {"run": 0.05} and back[0]["n_trades"] == 321
    assert back[0]["timestamp"].endswith("+00:00")  # UTC


def test_read_skips_a_broken_line(tmp_path):
    ledger.append([ledger.trial_row("a", {}, None, 0, {})])
    with ledger.path().open("a") as f:
        f.write('{"id": "half')
    assert len(ledger.read()) == 1


def test_append_failure_does_not_raise(tmp_path, monkeypatch):
    d = tmp_path / "is_a_dir"
    d.mkdir()
    monkeypatch.setenv("KABUSCOUT_TRIALS", str(d))
    assert ledger.append([ledger.trial_row("a", {}, None, 0, {})]) == 0


def test_n_is_historical_plus_ledger_rows():
    h = ledger.historical()
    assert h["historical_trials"] == h["parts"]["research_log"]["trials"] + h["parts"]["journal_manual"]["trials"]
    ledger.append([ledger.trial_row("a", {}, None, 0, {}) for _ in range(7)])
    n = ledger.n_trials()
    assert n["ledger"] == 7 and n["N"] == h["historical_trials"] + 7


def test_n_adds_account_research_after_cutoff_from_research_log():
    con = sqlite3.connect(":memory:")
    con.executescript(research.SCHEMA)
    cut = ledger.historical()["research_log_cutoff"]
    ins = "INSERT INTO research_log (run_at, strategy, trials) VALUES (?,?,?)"
    con.execute(ins, ("2026-12-01T00:00:00", "_gate", 6))   # cutoff より前（historical に入っている）
    con.execute(ins, ("2026-12-12T00:00:00", "_gate", 6))   # 後 → 足す
    con.execute(ins, ("2026-12-12T00:00:01", "pullback_25", 200))  # 台帳に行がある研究 → 足さない
    assert cut < "2026-12-12"
    n = ledger.n_trials(con=con)
    assert n["account_after_cutoff"] == 6 and n["N"] == n["historical"] + 6


def test_sharpe_variance_uses_daily_only_and_skips_missing():
    rows = [dict(sharpe_daily=x) for x in (0.01, 0.03, None, 0.05)]
    v, n = ledger.sharpe_variance(rows)
    assert n == 3 and v == pytest.approx(np.var([0.01, 0.03, 0.05], ddof=1))
    assert ledger.sharpe_variance([dict(sharpe_daily=None)]) == (None, 0)


# ---------------------------------------------------------------- 研究ループからの記録
class _Fake:
    key = "fake"

    def loose(self):
        return {"x": 0.0}

    def detect(self, df, p):
        return df["x"] >= p["x"]


def _S(n=300, H=10):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=n)
    m = 2 * n
    closes = 1000 * np.cumprod(1 + rng.normal(0, 0.02, (H, m)), axis=0)
    x = rng.integers(1, H + 1, m)
    ret = closes[x - 1, np.arange(m)] / 1000 - 1
    S = pd.DataFrame(dict(date=np.repeat(dates, 2), code="1001", x=rng.uniform(0, 1, m), entry=1000.0,
                          exit_days=x.astype(float), ret=ret, net=ret - 0.002))
    return S, closes


def test_ledger_params_writes_one_row_per_trial(cfg):
    S, closes = _S()
    research._ledger_params(cfg, S, [(_Fake(), {"x": 0.2}), (_Fake(), {"x": 0.9}), (_Fake(), {"x": 2.0})], 0.002, closes=closes)
    rows = ledger.read()
    assert [r["params"]["x"] for r in rows] == [0.2, 0.9, 2.0]
    assert rows[0]["n_trades"] == int((S["x"] >= 0.2).sum()) and rows[0]["sharpe_daily"] is not None
    assert rows[2]["n_trades"] == 0 and rows[2]["sharpe_daily"] is None  # 取引0件の試行も数える
    assert all(r["source"] == "research:params" for r in rows)


def test_ledger_params_without_prices_still_counts_every_trial(cfg):
    S, _ = _S()
    research._ledger_params(cfg, S, [(_Fake(), {"x": 0.2}), (_Fake(), {"x": 0.5})], 0.002)  # 株価が無い
    rows = ledger.read()
    assert len(rows) == 2 and all(r["sharpe_daily"] is None for r in rows)


def test_ledger_params_never_raises(cfg):
    research._ledger_params(cfg, pd.DataFrame({"date": []}), [(_Fake(), {"x": 0.1})], 0.002)  # 列が足りない
    assert all(r["sharpe_daily"] is None for r in ledger.read())  # 例外は出さない（数えられる行は残す）


def test_search_one_records_every_plan(cfg):
    rng = np.random.default_rng(3)
    n, H = 400, 5
    dates = pd.bdate_range("2010-01-01", periods=n)
    base = 1000 * np.cumprod(1 + rng.normal(0, 0.01, (H, n)), axis=0)
    paths = dict(entry=np.full(n, 1000.0), o=base, h=base * 1.01, l=base * 0.99, c=base)
    years = pd.Series(dates.year)
    ctx = dict(in_s=np.ones(n, bool), in_v=np.zeros(n, bool), normal=np.ones(n, bool), atr=np.full(n, 10.0),
               stop="intraday", yidx=(years - years.min()).to_numpy(), n_years=int(years.nunique()), dates=dates.to_numpy(),
               rec=ledger.Recorder(cfg, dates, 0.002))
    con = sqlite3.connect(":memory:")
    con.executescript(research.SCHEMA)
    rc = dict(cfg["research"], min_trades_per_year=1, min_years=1)
    plans = [dict(tp_atr=t, sl_atr=1.0, horizon_days=H) for t in (1.0, 2.0, 3.0)]
    research._search_one(con, rc, "_plan", "全体", np.ones(n, bool), plans[0], plans, paths, ctx, dict(vault_uses=0))
    ctx["rec"].flush()
    rows = ledger.read()
    assert len(rows) == len(plans) == con.execute("SELECT SUM(trials) FROM research_log").fetchone()[0]
    assert all(r["source"] == "research:plan" and r["n_trades"] == n for r in rows)


def test_search_one_without_recorder_is_unchanged(cfg):
    """台帳の記録の有無で、研究ループの判定（research_log の中身）は変わらない。"""
    rng = np.random.default_rng(5)
    n, H = 300, 5
    dates = pd.bdate_range("2012-01-01", periods=n)
    base = 1000 * np.cumprod(1 + rng.normal(0, 0.01, (H, n)), axis=0)
    paths = dict(entry=np.full(n, 1000.0), o=base, h=base * 1.01, l=base * 0.99, c=base)
    years = pd.Series(dates.year)
    rc = dict(cfg["research"], min_trades_per_year=1, min_years=1)
    plans = [dict(tp_atr=t, sl_atr=s, horizon_days=H) for t in (1.0, 2.0) for s in (0.75, 1.0)]
    out = []
    for rec in (None, ledger.Recorder(cfg, dates, 0.002)):
        ctx = dict(in_s=np.ones(n, bool), in_v=np.zeros(n, bool), normal=np.ones(n, bool), atr=np.full(n, 10.0),
                   stop="intraday", yidx=(years - years.min()).to_numpy(), n_years=int(years.nunique()),
                   dates=dates.to_numpy(), rec=rec)
        con = sqlite3.connect(":memory:")
        con.executescript(research.SCHEMA)
        r = research._search_one(con, rc, "_plan", "全体", np.ones(n, bool), plans[0], plans, paths, ctx, dict(vault_uses=0))
        out.append(json.dumps({k: v for k, v in r.items() if k != "top"}, default=str, sort_keys=True))
    assert out[0] == out[1]


def test_bugfix_rerun_rows_are_kept_but_not_counted():
    ledger.append([ledger.trial_row("a", {}, None, 100, dict(sharpe_daily=x)) for x in (0.01, 0.03)])
    ledger.append([ledger.trial_row("a", {}, None, 100, dict(sharpe_daily=0.9), kind="bugfix_rerun", original_id="abc")])
    rows = ledger.read()
    assert len(rows) == 3 and rows[-1]["kind"] == "bugfix_rerun" and rows[-1]["original_id"] == "abc"
    n = ledger.n_trials(rows=rows)
    assert n["ledger"] == 2 and n["not_counted"] == 1 and n["N"] == n["historical"] + 2
    assert ledger.sharpe_variance(rows) == (pytest.approx(np.var([0.01, 0.03], ddof=1)), 2)


def test_only_trial_kind_is_counted():
    for k in ("trial", "eval_variant", "robustness_run", "bugfix_rerun"):
        ledger.append([ledger.trial_row("a", {}, None, 100, dict(sharpe_daily=0.01 if k == "trial" else 0.5), kind=k)])
    old = ledger.trial_row("a", {}, None, 100, dict(sharpe_daily=0.03))
    del old["kind"]  # kind の無い古い行は trial とみなす
    ledger.append([old])
    rows = ledger.read()
    n = ledger.n_trials(rows=rows)
    assert n["ledger"] == 2 and n["not_counted"] == 3
    assert ledger.sharpe_variance(rows)[1] == 2
    with pytest.raises(ValueError):
        ledger.trial_row("a", {}, None, 0, {}, kind="other")


# ---------------------------------------------------------------- 系統ごとの N と V（§132）
def _fam_base(f):
    h = ledger.historical()["families"]
    return h["distinct"][f] + h["journal_manual_each"]


def test_family_distinct_counts_add_up_to_research_log():
    h = ledger.historical()
    d = h["families"]["distinct"]
    assert sum(v for k, v in d.items() if k.startswith("rule:")) == 37_400
    assert d["plan"] == 14 * 280 and d["account"] == 17 + 6 + 3 and d["ai"] == 26 + 21 + 2


def test_family_of_old_rows():
    f = ledger.family_of
    assert f(dict(strategy_name="golden_cross", source="research:params")) == "rule:golden_cross"
    assert f(dict(strategy_name="golden_cross", source="research:plan")) == "plan"
    assert f(dict(strategy_name="_plan:squeeze", source="")) == "plan"
    assert f(dict(strategy_name="_portfolio")) == "account"
    assert f(dict(strategy_name="production_ai", source="gates")) == "ai"
    assert f(dict(strategy_name="something_else")) is None
    assert ledger.trial_row("golden_cross", {}, None, 0, {}, source="research:params")["family"] == "rule:golden_cross"


def test_same_setting_twice_adds_one_to_n():
    r = lambda: ledger.trial_row("golden_cross", {"a": 1, "b": 2}, None, 0, {}, source="research:params")
    ledger.append([r(), r()])
    ledger.append([ledger.trial_row("golden_cross", {"b": 2, "a": 1}, None, 0, {}, source="research:params")])  # 並びだけ違う
    n = ledger.n_trials(family="rule:golden_cross")
    assert n["per_family"]["rule:golden_cross"]["ledger_distinct"] == 1
    assert n["N"] == _fam_base("rule:golden_cross") + 1


def test_v_sample_and_bugfix_rerun_are_not_in_n():
    ledger.append([ledger.trial_row("golden_cross", {"i": i}, None, 0, dict(sharpe_daily=0.01 * i), source="gates:v_sample")
                   for i in range(40)])
    ledger.append([ledger.trial_row("golden_cross", {"x": 1}, None, 0, {}, source="gates", kind="bugfix_rerun", original_id="o")])
    assert ledger.n_trials(family="rule:golden_cross")["N"] == _fam_base("rule:golden_cross")
    V, n, src = ledger.sharpe_variance(ledger.read(), family="rule:golden_cross")  # v_sample は V には入る
    assert n == 40 and src == "family"


def test_combined_family_n_is_the_sum():
    ledger.append([ledger.trial_row("_portfolio", {"k": 1}, None, 0, {})])
    n = ledger.n_trials(family=["plan", "account"])
    assert n["N"] == ledger.n_trials(family="plan")["N"] + ledger.n_trials(family="account")["N"]
    assert n["per_family"]["account"]["ledger_distinct"] == 1


def test_variance_uses_only_the_family_and_falls_back_below_30_rows():
    ledger.append([ledger.trial_row("golden_cross", {"i": i}, None, 0, dict(sharpe_daily=0.001 * (i % 2)), source="gates:v_sample")
                   for i in range(30)])
    ledger.append([ledger.trial_row("squeeze", {"i": i}, None, 0, dict(sharpe_daily=0.1 * (i % 2)), source="gates:v_sample")
                   for i in range(30)])
    ledger.append([ledger.trial_row("_gate", {"i": i}, None, 0, dict(sharpe_daily=0.5 * i)) for i in range(3)])
    rows = ledger.read()
    V, n, src = ledger.sharpe_variance(rows, family="rule:golden_cross")
    assert src == "family" and n == 30
    assert V == pytest.approx(np.var([0.001 * (i % 2) for i in range(30)], ddof=1))
    Va, na, srca = ledger.sharpe_variance(rows, family="account")
    assert srca == "fallback_global" and na == 63 and Va == pytest.approx(ledger.sharpe_variance(rows)[0])
    assert ledger.sharpe_variance(rows) == ledger._variance(rows)  # family を省けば今までどおり (V, 行数)


def test_unknown_family_falls_back_to_global_n():
    ledger.append([ledger.trial_row("a", {}, None, 0, {})])
    n = ledger.n_trials(family="rule:no_such_rule")
    assert n["N"] == ledger.n_trials()["N"] and n["per_family"]["rule:no_such_rule"]["source"] == "fallback_global"
    assert n["unassigned_rows"] == 1
