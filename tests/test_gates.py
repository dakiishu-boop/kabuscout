"""戦略検証ゲート（research/gates.py）。作り物のデータだけで確かめる。"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import gates  # noqa: E402

from kabuscout import ledger  # noqa: E402

CAL = pd.bdate_range("2008-01-01", periods=4500)  # 約18年


@pytest.fixture(autouse=True)
def _ledger_path(tmp_path, monkeypatch):
    monkeypatch.setenv("KABUSCOUT_TRIALS", str(tmp_path / "trials.jsonl"))
    monkeypatch.setenv("GITHUB_SHA", "abc123")
    ledger._COMMIT.clear()


def _trades(n, drift, sd=0.02, seed=0, cal=CAL, hold=(1, 10), H=10):
    """作り物の取引: 約定値 1000 から、1日の騰落が平均 drift・標準偏差 sd の値動きで、1〜10日持って引けで決済。"""
    rng = np.random.default_rng(seed)
    si = np.sort(rng.integers(0, len(cal) - 20, n))
    x = rng.integers(hold[0], hold[1] + 1, n)
    closes = 1000 * np.cumprod(1 + rng.normal(drift, sd, (H, n)), axis=0)
    ret = closes[x - 1, np.arange(n)] / 1000 - 1
    t = pd.DataFrame(dict(signal_date=cal[si], entry_date=cal[si + 1], entry=1000.0, exit_days=x, ret=ret))
    return t, closes


def _cand(name, tc, **kw):
    t, closes = tc
    return gates.Candidate(name, {}, t, closes, CAL, **kw)


OK_LOOK = dict(ok=True, cuts=["x"], mismatches=[])


# ---------------------------------------------------------------- DSR の式
def test_expected_max_matches_known_value():
    """N=1000・V=1 で E[max] ≈ 3.25（依頼の検算値）。乱数での最大値の平均とも近い。"""
    e = gates.expected_max_sharpe(1000, 1.0)
    assert e == pytest.approx(3.25, abs=0.01)
    rng = np.random.default_rng(0)
    mc = rng.standard_normal((2000, 1000)).max(axis=1).mean()
    assert abs(e - mc) < 0.05


def test_expected_max_scales_with_sqrt_v():
    assert gates.expected_max_sharpe(1000, 4.0) == pytest.approx(2 * gates.expected_max_sharpe(1000, 1.0))


def test_dsr_is_half_when_sharpe_equals_the_benchmark():
    assert gates.deflated_sharpe(0.05, 1000, 0.0, 3.0, 0.05) == pytest.approx(0.5)


def test_dsr_hand_case():
    sr, sr0, T, sk, ku = 0.08, 0.03, 2500, -0.5, 6.0
    z = (sr - sr0) * math.sqrt(T - 1) / math.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2)
    assert gates.deflated_sharpe(sr, T, sk, ku, sr0) == pytest.approx(0.5 * (1 + math.erf(z / math.sqrt(2))))


def test_moments_are_plain_kurtosis_not_excess():
    rng = np.random.default_rng(1)
    sk, ku = gates.moments(rng.standard_normal(200000))
    assert abs(sk) < 0.02 and ku == pytest.approx(3.0, abs=0.05)


# ---------------------------------------------------------------- G1 打ち切りテスト
def _panel(n=300, k=4, seed=2):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    close = pd.DataFrame(1000 * np.cumprod(1 + rng.normal(0, 0.02, (n, k)), axis=0), index=idx, columns=list("abcd"))
    return {"close": close}


def test_truncation_test_passes_a_causal_signal():
    fn = lambda p: p["close"] > p["close"].rolling(5).mean()  # noqa: E731
    assert gates.truncation_test(fn, _panel())["ok"]


def test_truncation_test_catches_lookahead():
    fn = lambda p: p["close"].shift(-1) > p["close"]  # noqa: E731  翌日の終値を見ている
    r = gates.truncation_test(fn, _panel())
    assert not r["ok"] and r["mismatches"]


# ---------------------------------------------------------------- 各ゲート
def test_strong_edge_passes_all_gates():
    c = _cand("edge", _trades(3000, 0.004), lookahead=OK_LOOK)
    r = gates.evaluate(c, N=100, V=0.0004)
    assert r["verdict"] == "approved", {k: v["result"] for k, v in r["gates"].items()}
    assert r["gates"]["G4"]["pseudo"] is True and r["gates"]["G4"]["forward"]["status"] == "pending"


def test_g1_fails_without_truncation_result_or_with_same_day_entry():
    t, cl = _trades(500, 0.004)
    assert gates.evaluate(gates.Candidate("a", {}, t, cl, CAL), 100, 0.0004)["gates"]["G1"]["result"] == "FAIL"
    same = t.assign(entry_date=t["signal_date"])
    r = gates.evaluate(gates.Candidate("b", {}, same, cl, CAL, lookahead=OK_LOOK), 100, 0.0004)
    assert r["gates"]["G1"]["result"] == "FAIL" and r["failed_gate"] == "G1"


def test_g2_needs_100_trades():
    r = gates.evaluate(_cand("few", _trades(99, 0.004), lookahead=OK_LOOK), 100, 0.0004)
    assert r["gates"]["G2"]["result"] == "FAIL" and r["failed_gate"] == "G2"


def test_g3_double_cost():
    t, cl = _trades(2000, 0.0, 0.0)
    t["ret"] = 0.003  # 0.2% なら残るが 0.4% では負ける
    r = gates.evaluate(gates.Candidate("thin", {}, t, cl, CAL, lookahead=OK_LOOK), 100, 0.0004)
    assert r["gates"]["G3"]["result"] == "FAIL" and r["gates"]["G3"]["value"] == pytest.approx(-0.001)


def test_g4_uses_the_last_30_percent_and_g5_counts_windows():
    t, cl = _trades(3000, 0.004, seed=4)
    late = (t["signal_date"] >= CAL[int(len(CAL) * 0.6)]).to_numpy()
    cl[:, late] = 1000 * np.cumprod(np.full((cl.shape[0], late.sum()), 1 - 0.006), axis=0)  # 最後の4割は毎日下げる
    t.loc[late, "ret"] = cl[t.loc[late, "exit_days"].to_numpy() - 1, np.flatnonzero(late)] / 1000 - 1
    r = gates.evaluate(gates.Candidate("fade", {}, t, cl, CAL, lookahead=OK_LOOK), 100, 0.0004)
    assert r["gates"]["G4"]["result"] == "FAIL"
    assert r["gates"]["G5"]["value"] <= 4 and r["gates"]["G5"]["result"] == "FAIL"
    assert len(r["gates"]["G5"]["windows"]) == 6


def test_g6_t_equals_daily_sharpe_times_sqrt_t():
    r = gates.evaluate(_cand("x", _trades(1500, 0.001, seed=5), lookahead=OK_LOOK), 100, 0.0004)
    g6 = r["gates"]["G6"]
    assert g6["value"] == pytest.approx(r["sharpe_daily"] * math.sqrt(r["T"]))
    assert g6["value"] == pytest.approx(g6["sharpe_annual"] * math.sqrt(g6["years"]))


def test_g7_fails_without_variance():
    r = gates.evaluate(_cand("x", _trades(3000, 0.004), lookahead=OK_LOOK), 100, None)
    assert r["gates"]["G7"]["result"] == "FAIL" and r["verdict"] == "rejected"


# ---------------------------------------------------------------- 書き出し
def test_run_writes_verdict_and_counts_itself_in_the_ledger(tmp_path):
    ledger.append([ledger.trial_row("old", {}, None, 0, dict(sharpe_daily=x)) for x in (0.01, -0.02, 0.005)])
    t, cl = _trades(3000, 0.004)
    c = gates.Candidate("edge", {"p": 1}, t, cl, CAL, lookahead=OK_LOOK)
    r = gates.run(c, out_dir=tmp_path / "verdicts")
    f = tmp_path / "verdicts" / f"{r['id']}.json"
    saved = json.loads(f.read_text())
    assert saved["verdict"] == r["verdict"] and set(saved["gates"]) == set(gates.ORDER)
    assert saved["N_detail"]["ledger"] == 3 and saved["gates"]["G7"]["N"] == ledger.historical()["historical_trials"] + 4
    rows = ledger.read()
    assert len(rows) == 4 and rows[-1]["source"] == "gates" and rows[-1]["verdict"] == r["verdict"]


# ---------------------------------------------------------------- エッジの無いシグナル 1000本
def test_random_signals_almost_all_fail_g6_and_g7():
    rng = np.random.default_rng(123)
    # エッジの無いシグナル: ドリフトの無い値動き（1日の騰落の平均0）で、ランダムな日に買って 1〜10日持つ
    cands = [_cand(f"rand{i}", _trades(300, 0.0, seed=10_000 + i), lookahead=OK_LOOK) for i in range(1000)]
    th = gates.thresholds()
    srs = [ledger.series_stats(gates._daily(c, th["base_cost_roundtrip"]).to_numpy())["sharpe_daily"] for c in cands]
    V = float(np.var(srs, ddof=1))
    res = [gates.evaluate(c, N=1000, V=V, th=th) for c in cands]
    g6 = sum(r["gates"]["G6"]["result"] == "PASS" for r in res)
    g7 = sum(r["gates"]["G7"]["result"] == "PASS" for r in res)
    both_fail = sum(r["gates"]["G6"]["result"] == "FAIL" or r["gates"]["G7"]["result"] == "FAIL" for r in res)
    print(f"\nエッジなし1000本: G6 合格 {g6}・G7 合格 {g7}・G6かG7で落ちた {both_fail}・approved "
          f"{sum(r['verdict'] == 'approved' for r in res)}")
    assert both_fail >= 990
    assert g7 <= 5
    assert sum(r["verdict"] == "approved" for r in res) == 0


def test_report_recomputes_the_same_dsr():
    import gates_report
    t, cl = _trades(3000, 0.001, seed=9)
    r = gates.evaluate(gates.Candidate("x", {}, t, cl, CAL, lookahead=OK_LOOK), N=5000, V=0.0004)
    p = gates_report.dsr_parts(r["gates"]["G7"])
    assert p["DSR"] == pytest.approx(r["gates"]["G7"]["value"], abs=1e-12)


def test_bugfix_rerun_does_not_add_to_n(tmp_path):
    ledger.append([ledger.trial_row("old", {}, None, 0, dict(sharpe_daily=x)) for x in (0.01, -0.02, 0.005)])
    t, cl = _trades(3000, 0.004)
    c = gates.Candidate("edge", {}, t, cl, CAL, lookahead=OK_LOOK)
    r = gates.run(c, out_dir=tmp_path, kind="bugfix_rerun", original_id="orig1")
    assert r["gates"]["G7"]["N"] == ledger.historical()["historical_trials"] + 3
    assert r["kind"] == "bugfix_rerun" and r["original_id"] == "orig1"
    row = ledger.read()[-1]
    assert row["kind"] == "bugfix_rerun" and row["original_id"] == "orig1"
    assert ledger.n_trials()["N"] == ledger.historical()["historical_trials"] + 3


# ---------------------------------------------------------------- 系統ごとの G7（§132）
def test_run_with_family_judges_g7_on_family_n_and_v_and_records_reference(tmp_path):
    ledger.append([ledger.trial_row("golden_cross", {"i": i}, None, 0, dict(sharpe_daily=0.002 * (i % 5)), source="gates:v_sample")
                   for i in range(40)])
    ledger.append([ledger.trial_row("squeeze", {"i": i}, None, 0, dict(sharpe_daily=0.05 * (i % 5)), source="gates:v_sample")
                   for i in range(40)])
    t, cl = _trades(3000, 0.004)
    c = gates.Candidate("golden_cross", {"p": 1}, t, cl, CAL, lookahead=OK_LOOK, family="rule:golden_cross")
    r = gates.run(c, out_dir=tmp_path)
    fg, g7 = r["family_gate"], r["gates"]["G7"]
    h = ledger.historical()["families"]
    assert fg["N_f"] == h["distinct"]["rule:golden_cross"] + h["journal_manual_each"] + 0 + 1  # v_sample は数えず、この判定の分 +1
    assert g7["N"] == fg["N_f"] and g7["V"] == pytest.approx(np.var([0.002 * (i % 5) for i in range(40)], ddof=1))
    assert fg["v_source"] == "family" and fg["V_rows"] == 40
    assert g7["reference"]["N"] == ledger.historical()["historical_trials"] + 80 + 1  # 今までの数え方（v_sample も数える）
    assert fg["reference_DSR"] == g7["reference"]["DSR"]
    assert ledger.read()[-1]["family"] == "rule:golden_cross"


def test_reference_dsr_does_not_change_the_verdict():
    t, cl = _trades(3000, 0.001)  # 系統の N・V では G7 合格、今までの全体の N・V なら不合格になる強さ
    c = gates.Candidate("x", {}, t, cl, CAL, lookahead=OK_LOOK)
    a = gates.evaluate(c, N=10, V=0.0001)
    b = gates.evaluate(c, N=10, V=0.0001, reference=dict(N=92_600, V=0.00139))
    assert a["verdict"] == b["verdict"] == "approved" and a["gates"]["G7"]["value"] == b["gates"]["G7"]["value"]
    assert b["gates"]["G7"]["reference"]["DSR"] < 0.95 <= b["gates"]["G7"]["value"]
    assert "reference" not in a["gates"]["G7"]


def test_family_with_few_rows_records_fallback_global(tmp_path):
    ledger.append([ledger.trial_row("old", {}, None, 0, dict(sharpe_daily=x)) for x in (0.01, -0.02, 0.005)])
    t, cl = _trades(3000, 0.004)
    r = gates.run(gates.Candidate("production_ai", {}, t, cl, CAL, lookahead=OK_LOOK, family="ai"), out_dir=tmp_path)
    assert r["family_gate"]["v_source"] == "fallback_global" and r["family_gate"]["V_rows"] == 3
