"""ゲートの判定の中身を読むだけ（python -m kabuscout gates-report）。試行台帳には書かない。
data/verdicts/*.json の G7（DSR）の内訳と、試行台帳の V の材料（取引数の分布）をログに出す。"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "research")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

from kabuscout import ledger  # noqa: E402


def dsr_parts(g7: dict) -> dict:
    """G7 の値から z と DSR を計算し直す（gates.deflated_sharpe と同じ式）。"""
    sr, sr0, T, sk, ku = g7["sr_daily"], g7["sr0_daily"], g7["T"], g7["skew"], g7["kurtosis"]
    den = 1 - sk * sr + (ku - 1) / 4 * sr ** 2
    z = (sr - sr0) * math.sqrt(T - 1) / math.sqrt(den)
    return dict(N=g7["N"], V=g7["V"], SR0=sr0, SR=sr, T=T, skew=sk, kurt=ku, z=z, DSR=0.5 * (1 + math.erf(z / math.sqrt(2))))


def main(cfg: dict) -> dict:
    vdir = cfg["data"]["db_path"].parent / "verdicts"
    out = {}
    for f in sorted(vdir.glob("*.json")):
        r = json.loads(f.read_text())
        g7 = r["gates"]["G7"]
        out[r["strategy_name"]] = dict(id=r["id"], evaluated_at=r["evaluated_at"], sharpe_annual=r["sharpe_annual"],
                                       n_trades=r["n_trades"], g4=r["gates"]["G4"]["value"], g5=r["gates"]["G5"]["value"],
                                       g3=r["gates"]["G3"]["value"],
                                       g7=dsr_parts(g7) if g7.get("sr_daily") is not None else g7)
    rows = ledger.read(cfg)
    v = [r for r in rows if r.get("sharpe_daily") is not None]
    n = np.array([r["n_trades"] for r in v]) if v else np.array([])
    x = np.array([r["sharpe_daily"] for r in v]) if v else np.array([])
    vinfo = dict(rows=len(rows), with_sharpe=len(v), n_min=int(n.min()) if len(n) else None,
                 n_median=float(np.median(n)) if len(n) else None, V=float(x.var(ddof=1)) if len(x) > 1 else None,
                 V_100plus=float(x[n >= 100].var(ddof=1)) if (n >= 100).sum() > 1 else None, n_100plus=int((n >= 100).sum()))
    res = dict(verdicts=out, v_material=vinfo)
    print("===GATES-REPORT-BEGIN===")
    print(json.dumps(res, ensure_ascii=False, default=str))
    print("===GATES-REPORT-END===")
    from kabuscout import site
    from kabuscout.db import connect
    site.build(connect(cfg["data"]["db_path"]), cfg)
    return res
