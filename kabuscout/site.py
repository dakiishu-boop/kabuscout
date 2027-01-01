"""Webページ生成。トップ（site/index.html）はフクロウ（版2）の注文票・しくみ・記録（front.html をそのまま置く。一覧は、開いた人のブラウザが
fast-book ブランチから読む）。前の AI の画面は、DB の中身を1枚の静的 HTML（site/old.html）に書き出す。
GitHub Actions がこれを GitHub Pages に公開する。外部ライブラリなしで、スマホでも軽く表示できる。"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from . import duel, regimes, report
from .config import ROOT
from .risk import stop_lines
from .strategies import STRATEGIES

TEMPLATE = Path(__file__).with_name("site_template.html")  # 前の AI の画面
FRONT = Path(__file__).with_name("front.html")              # トップ（フクロウ＝版2）


def _records(df: pd.DataFrame) -> list[dict]:
    out = []
    for row in df.to_dict("records"):
        out.append({k: (None if isinstance(v, float) and (math.isnan(v) or math.isinf(v)) else v) for k, v in row.items()})
    return out


def _prices(cfg: dict, codes: list[str], n: int = 130) -> dict:
    from .data import PriceStore
    if not codes:
        return {}
    start = (pd.Timestamp.today() - pd.Timedelta(days=int((n + 80) * 1.6))).strftime("%Y-%m-%d")
    p = PriceStore(cfg["data"]["price_dir"]).load(start=start, codes=codes)
    out = {}
    for c in codes:
        if c not in p["close"].columns:
            continue
        df = pd.DataFrame({f: p[f][c] for f in ("open", "high", "low", "close")}).dropna()
        if df.empty:
            continue
        df["ma25"] = df["close"].rolling(25).mean()
        df["ma75"] = df["close"].rolling(75).mean()
        df = df.tail(n).astype(float).round(1)
        rec = {k: [None if v != v else v for v in df[k].tolist()] for k in df.columns}
        rec["date"] = [d.strftime("%Y-%m-%d") for d in df.index]
        out[c] = rec
    return out


def _sources(cfg: dict) -> dict:
    from . import earnings, flows, tdnet
    ev, td = earnings.load(cfg), tdnet.load(cfg)
    return dict(flows=flows.history_days(cfg),
                tdnet=None if td is None else dict(rows=int(len(td)), since=str(td["pubdate"].min())[:10],
                                                   counts=td["events"].str.split(",").explode().value_counts().to_dict()),
                earnings=None if ev is None else dict(codes=int(ev["code"].nunique()), events=int(len(ev)),
                                                      since=str(ev["date"].min())[:10]))


def _without(d: dict | None, key: str) -> dict | None:
    return None if d is None else {k: v for k, v in d.items() if k != key}


def collect(con, cfg: dict) -> dict:
    q = lambda s, p=(): pd.read_sql(s, con, params=p)
    sums = q("SELECT data_date, json FROM summaries ORDER BY data_date DESC LIMIT 60")
    summaries = [json.loads(s) for s in sums["json"]]
    signals = q("SELECT date, code, name, strategies, prob, rank, close, tp, sl, reasons, earnings, label, ret, "
                "exit_days, labeled, exp_ret, label_plan, ret_plan, exit_plan, labeled_plan FROM signals ORDER BY date DESC, rank LIMIT 1500")
    positions = q("SELECT * FROM paper_positions WHERE status!='archived' ORDER BY id DESC")
    cap = cfg["paper_trading"]["capital_jpy"]
    eqs = q("SELECT equity FROM paper_equity WHERE capital=? ORDER BY date", (cap,))["equity"]
    paper_dd = float(eqs.iloc[-1] / max(eqs.max(), cap) - 1) if len(eqs) else None
    from . import health
    paper_health = health.check(con, cfg)
    core_p = cfg["data"]["db_path"].parent / "core.json"
    core_state = json.loads(core_p.read_text()) if core_p.exists() and float((cfg["paper_trading"].get("core") or {}).get("share") or 0) > 0 else None
    models = q("SELECT version, trained_at, data_end, n_train, metrics, active FROM models ORDER BY version DESC LIMIT 30")
    models["metrics"] = models["metrics"].map(json.loads)
    stats = q("SELECT * FROM strategy_stats WHERE date=(SELECT MAX(date) FROM strategy_stats)")

    latest = summaries[0]["date"] if summaries else None
    codes = set(signals.loc[signals["date"] == latest, "code"]) if latest else set()
    codes |= set(positions.loc[positions["status"].isin(["open", "pending"]), "code"])
    prices = _prices(cfg, sorted(codes))

    # 保有中の現在値
    last_close = {c: prices[c]["close"][-1] for c in positions.loc[positions["status"] == "open", "code"] if c in prices}

    base = cfg["data"]["db_path"].parent
    load_json = lambda name: json.loads((base / name).read_text()) if (base / name).exists() else None
    from .pool import POOL_VERSION
    seeds = load_json("stop_seeds.json")  # 乱数の種7つの過去ペーパートレード（§117）。運の幅としてページに出す（§119、§108 の A-07）
    if not seeds or seeds.get("pool_version") != POOL_VERSION:  # シグナル表の版が変わったら古い値は出さない（risk.stop_lines と同じ）
        seeds = None
    return dict(
        backtest=_without(load_json("backtest.json"), "expect"), seeds=seeds, research=load_json("research.json"), events=regimes.events_table(),
        data_sources=_sources(cfg),
        generated=datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y-%m-%d %H:%M"),
        duel=duel.collect(con, cfg, signals),  # 「直感 vs AI」タブ（公開の株価だけ。見る人の選択は含まない）
        summaries=summaries, signals=_records(signals), answers=report._safe_answers(con, cfg),
        prob_name=report.prob_name(cfg), prob_note=report.prob_note(cfg), positions=_records(positions),
        models=_records(models), stats=_records(stats), prices=prices, last_close=last_close, paper_dd=paper_dd, paper_health=paper_health, core_state=core_state,
        strategies={s.key: dict(name=s.name, desc=s.desc) for s in STRATEGIES},
        config=dict(capital=cfg["paper_trading"]["capital_jpy"], horizon=cfg["labeling"]["horizon_days"],
                    tp_atr=cfg["labeling"]["tp_atr"], sl_atr=cfg["labeling"]["sl_atr"],
                    max_positions=cfg["paper_trading"]["max_positions"], picks_per_day=cfg["paper_trading"]["picks_per_day"],
                    risk_per_trade=cfg["paper_trading"].get("risk_per_trade"),
                    nikkei_div=report.NIKKEI_DIV, nikkei_fee=report.NIKKEI_FEE,  # 日経平均を NISA で持った場合の概算（§120）
                    dd_review=stop_lines(cfg)[0], stop_review_dd=stop_lines(cfg)[1],
                    stop_mode=cfg["labeling"].get("stop_mode", "intraday"),
                    consensus=cfg["paper_trading"].get("consensus") or 0,
                    weak_consensus=cfg["paper_trading"].get("weak_consensus") or 0,
                    core_share=float((cfg["paper_trading"].get("core") or {}).get("share") or 0),
                    # 研究ループが採用した、今使っているルール（手元の検証を本番と揃えるためにも公開する）
                    plans=cfg["labeling"].get("per_strategy") or {}, model_params=cfg["learning"].get("model_params"),
                    extra_features=cfg["learning"].get("extra_features") or [], specialists=cfg["learning"].get("specialists") or [], seeds=cfg["learning"].get("seeds", 1),
                    max_per_sector=cfg["paper_trading"].get("max_per_sector"),
                    crisis_weight=cfg["learning"].get("crisis_weight", 0.3)),
    )


def build(con, cfg: dict, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or ROOT / "site"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.dumps(collect(con, cfg), ensure_ascii=False, default=str, separators=(",", ":"))
    data = data.replace("</", "<\\/")  # <script> 内に安全に埋め込む
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", data)
    (out_dir / "old.html").write_text(html)
    path = out_dir / "index.html"
    path.write_text(FRONT.read_text())
    (out_dir / ".nojekyll").write_text("")
    write_status(con, out_dir)
    return path


def write_status(con, out_dir: Path) -> Path:
    """最後に処理が済んだデータ日付だけを書いた小さなファイル。daily.yml の予備起動が「その日の分はもう済んだか」を
    これで判断する（実行の成否では、株価が揃わずに何もせず終わった実行も「成功」に数えてしまう。ジャーナル §100）。"""
    from .pipeline import is_trading_day
    row = con.execute("SELECT MAX(data_date) FROM runs WHERE status='ok'").fetchone()
    last = row[0] if row else None
    nxt = None
    if last:  # 次に処理が要る営業日（祝日の日に予備の起動が全銘柄を取りに行かないように）
        d = pd.Timestamp(last) + pd.Timedelta(days=1)
        while not is_trading_day(d):
            d += pd.Timedelta(days=1)
        nxt = d.strftime("%Y-%m-%d")
    cov = None
    if last:  # その日だけ株価が欠けた銘柄の数（ジャーナル §116）。古い日の記録には無い
        r = con.execute("SELECT json FROM summaries WHERE data_date=?", (last,)).fetchone()
        try:
            cov = (json.loads(r[0]).get("coverage") if r and r[0] else None)
        except ValueError:
            cov = None
    path = out_dir / "status.json"
    path.write_text(json.dumps(dict(data_date=last, next_needed=nxt, coverage=cov,
                                    generated=datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y-%m-%d %H:%M")),
                               ensure_ascii=False))
    return path
