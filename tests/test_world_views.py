"""§171 の参考の見方4つ。人工の月ごとの値だけで確かめる。"""
import json

import numpy as np
import pandas as pd
import pytest

from research import world_170 as W
from research import world_views as X

MO = pd.period_range("2010-01", "2026-12", freq="M")


def country(cc, seed, base=0.004, add=0.003, add_new=None, season=0.0, rho=0.0):
    r = np.random.default_rng(seed)
    e = r.normal(0, 0.005, len(MO))
    for t in range(1, len(e)):
        e[t] += rho * e[t - 1]
    new = np.asarray(MO.year >= 2025)
    b = base + 0.3 * e
    v = b + np.where(new & (add_new is not None), add_new if add_new is not None else 0, add) + 0.7 * e + season * (np.asarray(MO.quarter) == 1)
    s = lambda x: dict(zip(MO.astype(str), x))  # noqa: E731
    return dict(cc=cc, name=W.CC[cc].name, month=dict(base_edge=s(b), v2_edge=s(v), v2_ic=s(0.05 + r.normal(0, 0.02, len(MO))), v2_spread=s(np.full(len(MO), 0.05))))


def world(**k):
    return [country(c, q, **k) for q, c in enumerate(W.CC)]


def test_added_part_fades_only_when_it_fades():
    a, b = world(add_new=-0.003), world()
    assert X.two(a, X.added)["t"] < -1.5 < X.two(b, X.added)["t"]
    assert abs(X.two(a, "base_edge")["t"]) < 2
    assert "足した分は、世界中で薄れた" in X.text(a) and "日本だけ・たまたま" in X.text(b)


def test_power_fresh_and_runs():
    assert X.power(world())["ratio"].median() > 1.3                 # 相関の列は 0.05/0.02、上位25 は 0.007/0.005
    assert X.fresh(world(season=0.006))["t"] > 2 > X.fresh(world())["t"]
    assert X.runs(world(rho=0.7))["auto"].median() > 0.4 and abs(X.runs(world())["auto"].median()) < 0.2


def test_log_lines_come_back_as_the_same_numbers():
    rs = world()
    log = "\n".join(f"2026-12-25T06:10:00Z DATA {r['cc']} " + json.dumps({k: {q: round(1e4 * v) for q, v in z.items()} for k, z in r["month"].items()}, separators=(",", ":")) for r in rs)
    back = X.from_log(log)
    assert [r["cc"] for r in back] == list(W.CC)
    assert X.two(back, "v2_edge")["old"] == pytest.approx(X.two(rs, "v2_edge")["old"], abs=1e-4)
    assert "参考4" in X.text(back)
