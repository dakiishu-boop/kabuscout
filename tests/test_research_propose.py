"""口座の形（買い控え・同時保有数・弱い相場の合意）は、研究で合格しても本番を変えずに提案にする（ジャーナル §110）。"""
import json
import sqlite3

import numpy as np
import pandas as pd

from kabuscout import backtest, report, research


def _cfg(tmp_path, auto=None):
    rc = dict(vault_days=60, alpha=0.05, gate_candidates=[{"name": "良い買い控え", "max_new": 1}])
    if auto is not None:
        rc["auto_apply_account_rules"] = auto
    return {"research": rc, "paper_trading": {"gate": None}, "data": {"db_path": tmp_path / "kabu.db"}}


def _fake_simulate(monkeypatch):
    """買い控えありの方が毎年はっきり良い口座（t が大きく、金庫でも勝つ）。"""
    cal = pd.bdate_range("2008-01-01", "2026-06-30")
    rng = np.random.default_rng(0)
    base = np.cumprod(1 + rng.normal(0.0003, 0.01, len(cal)))

    def sim(preds, cal_, cfg, kind, gate=None, **kw):
        boost = np.cumprod(np.full(len(cal), 1.0004)) if gate else 1.0
        return {"equity": pd.Series(1e6 * base * boost, index=cal)}

    monkeypatch.setattr(backtest, "simulate", sim)
    return cal


def _con():
    con = sqlite3.connect(":memory:")
    con.executescript(research.SCHEMA)
    return con


def test_gate_search_proposes_without_touching_production(tmp_path, monkeypatch):
    cal = _fake_simulate(monkeypatch)
    cfg = _cfg(tmp_path)
    res = research.gate_search(_con(), cfg, pd.DataFrame(), cal)
    assert res["proposed"] and not res["adopted"]
    assert res["reason"].startswith("提案（本番は変えていない")
    assert not (tmp_path / "strategy_params.json").exists()


def test_old_behaviour_is_still_available(tmp_path, monkeypatch):
    cal = _fake_simulate(monkeypatch)
    cfg = _cfg(tmp_path, auto=True)
    res = research.gate_search(_con(), cfg, pd.DataFrame(), cal)
    assert res["adopted"] and not res.get("proposed")
    assert json.loads((tmp_path / "strategy_params.json").read_text())["gate"]["name"] == "良い買い控え"


def test_as_proposal_leaves_rejections_alone():
    cfg = {"research": {}}
    r = research._as_proposal(cfg, dict(adopted=False, reason="偶然の範囲"))
    assert not r.get("proposed") and r["reason"] == "偶然の範囲"
    r = research._as_proposal(cfg, dict(adopted=True, reason="採用「同時8銘柄」: 年率 +1%→+2%"))
    assert r["proposed"] and not r["adopted"] and r["reason"] == "提案（本番は変えていない。反映はユーザーのOKの後）「同時8銘柄」: 年率 +1%→+2%"


def test_report_marks():
    assert report._mark({"adopted": True}) == "✅"
    assert report._mark({"adopted": False, "proposed": True}) == "💡"
    assert report._mark({"adopted": False}) == "・"
