"""見張り（週次レポートの「AI の効き（選ぶ力）」）を種7本の中央値で判断する（ジャーナル §137、ユーザーの決定 2026-12-13）。
7本が使えない週（版・終わりの日のずれ、曲線の無い古いファイル、計算の失敗）は、今までの1本の判定に戻って理由を書き添える。"""
import json

import numpy as np
import pandas as pd
import requests

from kabuscout import backtest
from kabuscout import upkeep as u

PV = 16
DATES = pd.date_range("2008-01-04", periods=900, freq="W-FRI")
R = np.random.default_rng(0).normal(0.001, 0.02, len(DATES))
RND = 1e6 * np.exp(np.cumsum(R))


def _to(x):
    return [[d.strftime("%Y-%m-%d"), float(v)] for d, v in zip(DATES, x)]


def _ai(edge_last, seed=0):
    """AI はランダムより毎週 0.3% 良く、最後の104週だけ edge_last に変える（tests/test_upkeep.py の _bt と同じ作り）"""
    rng = np.random.default_rng(seed)
    edge = np.full(len(DATES), 0.003) + rng.normal(0, 0.004, len(DATES))
    edge[-104:] = edge_last
    return 1e6 * np.exp(np.cumsum(R + edge))


def _bt(edge_last=0.003):
    return dict(start="2008-01-04", end=DATES[-1].strftime("%Y-%m-%d"), curve=dict(ai=_to(_ai(edge_last)), random=_to(RND), index=_to(RND)))


def _seeds(lasts, pv=PV, end=None, curves=True):
    c = {str(42 + k): _to(_ai(e, seed=k)) for k, e in enumerate(lasts)}
    return dict(pool_version=pv, end=end or DATES[-1].strftime("%Y-%m-%d"), seeds=[], worst_dd=-0.3,
                **(dict(curves=c, random=_to(RND), check=dict(match=True)) if curves else {}))


def test_seven_seed_median_decides_not_one_bad_seed():
    # backtest.json の1本（種42）は悪いが、7本のうち悪いのはその1本だけ → 中央値はふつう
    r = u.edge_report(_bt(-0.004), _seeds([-0.004] + [0.003] * 6), pool_version=PV)
    assert r["basis"] == "seeds" and r["status"] == "ok"
    assert all(len(w["per_seed"]) == 7 for w in r["windows"])
    assert r["windows"][1]["one_seed"]["percentile"] < 0.025  # 1本だけなら 🔴 だった
    assert "7本の中央値" in r["summary"] and any("種42 は backtest.json と一致" in d for d in r["details"])


def test_seven_seed_median_alerts_when_most_seeds_are_bad():
    r = u.edge_report(_bt(0.003), _seeds([-0.004] * 5 + [0.003] * 2), pool_version=PV)
    assert r["basis"] == "seeds" and r["status"] == "alert"
    assert r["windows"][1]["percentile"] < 0.025


def test_falls_back_to_one_seed_when_pool_version_differs():
    r = u.edge_report(_bt(-0.004), _seeds([0.003] * 7, pv=PV - 1), pool_version=PV)
    assert r["basis"] == "one" and r["status"] == "alert" and "版" in r["fallback"]
    assert any("1本（種42）の判定に戻した" in d for d in r["details"])


def test_falls_back_when_end_date_differs_and_says_the_job_failed():
    r = u.edge_report(_bt(), _seeds([0.003] * 7, end="2026-11-27"), seeds_failed="種7本の計算が失敗（run 1、failure）", pool_version=PV)
    assert r["basis"] == "one" and "終わりの日" in r["fallback"] and r["fallback"].startswith("種7本の計算が失敗")


def test_failure_note_does_not_discard_seeds_that_still_match():
    # 直近のジョブが失敗しても、前の回の7本が今週の backtest.json と同じ日に終わっていれば使える
    r = u.edge_report(_bt(), _seeds([0.003] * 7), seeds_failed="種7本の計算が失敗（run 1、failure）", pool_version=PV)
    assert r["basis"] == "seeds"


def test_falls_back_for_old_file_without_curves_or_missing_file():
    assert u.edge_report(_bt(), _seeds([0.003] * 7, curves=False), pool_version=PV)["basis"] == "one"
    r = u.edge_report(_bt(), None, pool_version=PV)
    assert r["basis"] == "one" and "無い" in r["fallback"]
    assert u.edge_report(_bt(), _seeds([0.003] * 6), pool_version=PV)["basis"] == "one"  # 6本しかない


def test_seeds_job_failure_reads_the_latest_seeds_job():
    class GH(u.GitHub):
        def __init__(self, resp):
            super().__init__(repo="o/r", token="", dry_run=True)
            self.resp = resp

        def get(self, path, **params):
            if path not in self.resp:
                raise requests.HTTPError("404")
            return self.resp[path]

    runs = {"repos/o/r/actions/workflows/research.yml/runs": {"workflow_runs": [{"id": 2}, {"id": 1}]}}
    failed = GH({**runs, "repos/o/r/actions/runs/2/jobs": {"jobs": [{"name": "research", "status": "completed", "conclusion": "success"}]},
                 "repos/o/r/actions/runs/1/jobs": {"jobs": [{"name": "seeds", "status": "completed", "conclusion": "timed_out"}]}})
    assert "失敗" in u.seeds_job_failure(failed) and "run 1" in u.seeds_job_failure(failed)
    ok = GH({**runs, "repos/o/r/actions/runs/2/jobs": {"jobs": [{"name": "seeds", "status": "completed", "conclusion": "success"}]}})
    assert u.seeds_job_failure(ok) is None
    assert u.seeds_job_failure(GH({})) is None  # 読めなければ何も言わない


def test_seed42_check_against_backtest_json():
    bt = _bt()
    same = [[d, round(v)] for d, v in bt["curve"]["ai"]]
    bt["curve"]["ai"] = [[d, round(v)] for d, v in bt["curve"]["ai"]]
    assert backtest.curve_check(same, bt)["match"]
    off = [[d, v * (1.01 if i == 500 else 1)] for i, (d, v) in enumerate(same)]
    c = backtest.curve_check(off, bt)
    assert not c["match"] and abs(c["max_rel_diff"] - 0.01) < 1e-9
    assert not backtest.curve_check(same[:-1], bt)["match"]  # 終わりの週がずれた


def test_seed_drawdowns_saves_curves_random_once_and_checks_seed42(cfg, monkeypatch):
    idx = pd.bdate_range("2020-01-01", periods=400)
    calls = {"random": 0}

    class Store:
        def __init__(self, *a):
            pass

        def load(self, fields=None, codes=None):
            return {"close": pd.DataFrame({codes[0]: np.ones(len(idx))}, index=idx)}

    def sim(pr, cal, c, pick="ai", seed=0, **k):
        if pick == "random":
            calls["random"] += 1
            return {"equity": pd.Series(1e6 + seed, index=cal)}
        return {"equity": pd.Series(np.linspace(1e6, 1.2e6, len(cal)) * (1 + 0.001 * (pr["k"].iloc[0])), index=cal),
                "trades": pd.DataFrame(dict(date=[cal[5]], net=[0.01], pnl=[1.0]))}

    monkeypatch.setattr(backtest, "PriceStore", Store)
    monkeypatch.setattr(backtest, "walk_forward", lambda c, ds, y, params=None, **k: pd.DataFrame(
        dict(date=[idx[0]], complete=[True], k=[params["random_state"] - 42])))
    monkeypatch.setattr(backtest, "with_stops", lambda p, c: p)
    monkeypatch.setattr(backtest, "with_sectors", lambda p, c: p)
    monkeypatch.setattr(backtest, "simulate", sim)
    monkeypatch.setattr("kabuscout.snapshot.log_fp", lambda *a, **k: None)
    monkeypatch.setattr("kabuscout.risk.write_proposal", lambda c: None)
    d = cfg["data"]["db_path"].parent
    eq42 = pd.Series(np.linspace(1e6, 1.2e6, len(idx)), index=idx)
    (d / "backtest.json").write_text(json.dumps(dict(end=str(idx[-1].date()), curve=dict(
        ai=backtest.weekly_curve(eq42), random=backtest.weekly_curve(pd.Series(1e6 + 2.0, index=idx))))))
    out = backtest.seed_drawdowns(cfg, pd.DataFrame())
    assert sorted(out["curves"]) == [str(s) for s in range(42, 49)] and out["random"]
    assert calls["random"] == 5  # ランダムは1回分（5回の平均）だけ
    assert out["check"]["match"] and out["check"]["random_match"]
    saved = json.loads((d / "stop_seeds.json").read_text())
    assert saved["curves"]["48"] == out["curves"]["48"] and "worst_dd" in saved
