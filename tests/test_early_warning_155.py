"""§155 の計算（research/early_warning_155.py）。作り物のデータだけで確かめる。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import early_warning_155 as ew  # noqa: E402

from kabuscout import forward  # noqa: E402

DAYS = [d for d in pd.bdate_range("2026-11-16", "2026-12-18") if d not in (pd.Timestamp("2026-11-23"), pd.Timestamp("2026-11-25"))]


def _m(ic, crisis):
    return pd.DataFrame(dict(ic=ic, uplift=0.0, crisis=crisis), index=pd.DatetimeIndex(DAYS, name="date"))


def _ref(means):
    return dict(crisis=dict(windows=len(means), window_means=list(means)))


def _series(v):
    return [[w, x, 0.0] for w, x in zip(ew.WEEKS, v)]


def test_weekly_values_match_production(cfg, monkeypatch):
    """forward.evaluate が書く forward.json の週の値と、こちらの週の値が同じ。"""
    rng = np.random.default_rng(1)
    all_days = pd.bdate_range("2026-11-02", periods=30)
    ds = pd.concat([pd.DataFrame(dict(date=d, code=[str(k) for k in range(30)], strategies="pullback_25", atr=1.0,
                                      ret=rng.normal(0, 0.05, 30), label=0, exit_days=5, complete=i < 20,
                                      crisis=int(i > 5))) for i, d in enumerate(all_days)], ignore_index=True)
    log = ds[["date", "code", "crisis"]].assign(ai_score=rng.random(len(ds)), stress=ds["crisis"].astype(float), run_at="x")
    monkeypatch.setattr(forward, "load", lambda *a, **k: log.copy())
    monkeypatch.setattr("kabuscout.learner.with_plan_outcomes", lambda d, c: d.assign(ret_plan=d["ret"], complete_plan=False))
    fw = forward.evaluate(cfg, ds)
    m, days = ew.live_days(cfg, ds)
    cmp = ew.compare(m, fw["ai"]["series"])
    assert len(cmp) == 4 and all(c["same"] for c in cmp)
    assert days["matured"].sum() == fw["matured_days"] == 20
    assert (days["crisis"] == days["recomputed"]).all()
    bad = json.loads(json.dumps(fw["ai"]["series"]))
    bad[0][1] += 0.0001
    assert not all(c["same"] for c in ew.compare(m, bad))


def test_week_is_complete_only_when_all_days_matured():
    days = pd.DataFrame(dict(matured=True, week=[str(p) for p in pd.DatetimeIndex(DAYS).to_period("W")]), index=pd.DatetimeIndex(DAYS))
    assert all(ew.complete(days, w) for w in ew.WEEKS)
    days.loc["2026-12-18", "matured"] = False
    assert not ew.complete(days, ew.WEEKS[-1]) and ew.complete(days, ew.WEEKS[-2])
    assert not ew.complete(days.drop(pd.Timestamp("2026-12-18")), ew.WEEKS[-1])   # 金曜がまだ記録に無い


def test_line_is_strict_and_above_means_watch():
    m = _m(0.0, 1)
    assert ew.verdict(_series([0.058] * 5), m, _ref([0.1] * 30))["reading"] == "見守る"
    assert ew.verdict(_series([0.0579] * 5), m, _ref([0.1] * 30))["below"]


def test_too_few_normal_days_cannot_split():
    n = len(DAYS)
    v = ew.verdict(_series([0.0] * 5), _m(0.0, [0] * 9 + [1] * (n - 9)), _ref([0.1] * 30))
    assert v["split"]["reading"] == "分けて判断できない" and "normal_ic" not in v["split"]
    ic = [0.2] * 10 + [0.0] * (n - 10)
    v = ew.verdict(_series([0.0] * 5), _m(ic, [0] * 10 + [1] * (n - 10)), _ref([0.1] * 30))
    assert v["split"]["reading"] == "特例の日だけ低い"


def test_past_comparison():
    m = _m(0.0, 1)
    assert ew.verdict(_series([0.0] * 5), m, _ref([0.1] * 30))["past"]["reading"] == "過去の特例の時期と比べても低い"
    assert ew.verdict(_series([0.0] * 5), m, _ref([-0.1] * 3 + [0.1] * 27))["past"]["reading"] == "過去の特例の時期にもあった低さ"
    assert "percentile" not in ew.verdict(_series([0.0] * 5), m, _ref([0.1] * 19))["past"]


def test_past_uses_only_whole_crisis_weeks_before_live():
    days = pd.bdate_range("2026-08-03", "2026-11-06")
    flag = (days < "2026-09-14").astype(int)
    flag[2] = 0   # 最初の週は混じり
    ds = pd.DataFrame(dict(date=np.repeat(days, 20), code="1", complete=True, crisis=np.repeat(flag, 20)))
    weeks = sorted({str(p) for p in days.to_period("W")})
    r = ew.past(dict(weeks=weeks, ic=[0.1] * len(weeks)), ds)
    assert r["last"] == "2026-10-19/2026-10-25" and r["mixed"]["weeks"] == 1
    assert r["crisis"]["weeks"] == 5 and r["crisis"]["windows"] == 1 and r["crisis"]["episodes"] == 1
