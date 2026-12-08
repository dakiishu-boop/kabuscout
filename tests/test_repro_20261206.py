"""12/6 の結果が再現できること（夜間 フェーズ3）。12/6 のデータ（Actions のキャッシュ）がある所だけで走る:
  KABUSCOUT_REPRO_20261206=1 python -m pytest -q tests/test_repro_20261206.py   （lab_p3.yml）
データの指紋（行数・SHA256）が記録と同じことを確かめてから、本番と同じ過去ペーパートレード（種42）の数字が完全に同じかを見る。"""
import json
import os
from pathlib import Path

import pytest

REC = json.loads((Path(__file__).resolve().parents[1] / "research" / "fingerprints" / "20261206.json").read_text())
pytestmark = pytest.mark.skipif(os.environ.get("KABUSCOUT_REPRO_20261206") != "1", reason="12/6 のデータがある所（lab_p3）だけ")


@pytest.fixture(scope="module")
def real():
    from kabuscout import pool
    from kabuscout.config import load_config
    from kabuscout.pipeline import dataset
    cfg = load_config()
    pl = pool.load(cfg)
    return cfg, pl, dataset(cfg, pl)


def test_fingerprint_matches_record(real):
    from kabuscout import snapshot
    cfg, pl, ds = real
    for name, df in (("pool", pl), ("dataset", ds)):
        fp = snapshot.fingerprint(df)
        assert (fp["last_date"], fp["rows"], fp["sha256"]) == (REC[name]["last_date"], REC[name]["rows"], REC[name]["sha256"])


def test_seed42_reproduces(real):
    from kabuscout import backtest, learner
    from kabuscout.data import PriceStore
    cfg, pl, ds = real
    p = dict(learner.model_params(cfg), random_state=42)
    pr = backtest.walk_forward(cfg, ds, cfg["backtest"]["start_year"], params=p, order="legacy")  # 12/6 は以前の並び
    pr = backtest.with_sectors(backtest.with_stops(pr[pr["complete"]], cfg), cfg)
    proxy = cfg["universe"]["market_proxy"]
    m = PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"][proxy].dropna()
    r = backtest.simulate(pr, m.index[m.index >= pr["date"].min()], cfg, "ai")
    st = backtest._stats(r["equity"], r["trades"])
    exp = REC["seed42"]
    assert (st["cagr"], st["max_dd"], st["trades"], st["sharpe"]) == (exp["cagr"], exp["max_dd"], exp["trades"], exp["sharpe"])
