"""毎月の自動実行（.github/workflows/us-monthly.yml、ジャーナル §104）。

手元のペーパー口座（作り物のお金）だけで、月末の判定 → 次の寄付の注文 → 次の実行で約定・評価、を回す。
- 証券会社はいつも paper。usscout.yaml が alpaca や live: true になっていても、ここからは実際の注文を出さない
- 口座の控え（--state のフォルダ）は private のリポジトリ kabuscout-backup の usscout-state ブランチ。始めに写し、終わったら書き戻す
- 控えに口座が無ければ止まる（--init のときだけ新しく作る）。何かの失敗で $6,700 の新しい口座ができて、記録が消えるのを防ぐ
- 影の口座（usscout.yaml の trading.shadow）: 既定にしなかった戦略を同じ資金で並べて記録する。比べるためだけ
- 同じ判定日の注文は1回だけ（trader.rebalance）。毎月1〜5日に起動しても、2回目からは約定と評価だけ
"""
from __future__ import annotations

import copy
import json
import logging
import os
import shutil
from pathlib import Path

from . import trader

log = logging.getLogger(__name__)
FILES = ("paper_account.json", "trader_state.json")
NAMES = {"hold_spy": "S&P500 を持ち続ける", "trend_spy": "S&P500＋10か月平均", "vol_managed_spy": "値動きで2倍の比率を変える",
         "lev_trend_spy": "上昇トレンドのときだけ2倍", "etf_rotation": "ETF ローテーション", "stock_mom": "個別株モメンタム"}


def accounts(cfg: dict) -> list[tuple[str, str, Path]]:
    """(口座の名前, 戦略, データのフォルダの中の置き場所)。本番の口座が先頭。"""
    t = cfg["trading"]
    out = [("本番", t.get("strategy", "hold_spy"), Path("."))]
    return out + [(f"影 {n}", n, Path("shadow") / n) for n in (t.get("shadow") or [])]


def _copy(cfg: dict, src_root: Path, dst_root: Path) -> None:
    for _, _, rel in accounts(cfg):
        for f in FILES:
            src, dst = src_root / rel / f, dst_root / rel / f
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            else:
                dst.unlink(missing_ok=True)


def _guard(have: bool, init: bool, where: Path) -> None:
    if not have and not init:
        raise SystemExit(f"ペーパー口座の控え（{where / 'paper_account.json'}）がありません。記録を消さないため止めました。"
                         "初めての実行のときだけ --init で新しく作ります")
    if have and init:
        raise SystemExit("ペーパー口座がもうあるので --init はしません（今までの記録を上書きしないため）")


def run(cfg: dict, state: Path | None = None, init: bool = False, now=None, data=None) -> dict:
    root = Path(cfg["data"]["dir"])
    if state is not None:
        state = Path(state)
        _guard((state / "paper_account.json").exists(), init, state)
        _copy(cfg, state, root)            # 手元に残っていた古い口座は使わない（控えが正）
    else:
        _guard((root / "paper_account.json").exists(), init, root)
    data = data if data is not None else trader.load(cfg)
    results, errors = [], []
    for name, strat, rel in accounts(cfg):
        c = copy.deepcopy(cfg)
        c["data"]["dir"] = root / rel
        c["data"]["dir"].mkdir(parents=True, exist_ok=True)
        c["trading"]["live"] = False        # この実行はペーパー口座だけ（live: true の設定でも、実際のお金の発注の窓口は作らない）
        try:
            r = trader.rebalance(c, strategy=strat, broker="paper", execute=True, data=data, now=now)
        except Exception as e:
            if rel == Path("."):
                raise                       # 本番の口座の失敗は、控えを書き戻さずに止める（次の日にやり直す）
            log.exception("%s の口座で失敗", name)
            errors.append(f"{name}: {e}")
            continue
        acct = json.loads((c["data"]["dir"] / "paper_account.json").read_text())
        r.update(account=name, capital=acct["capital"], cash=round(acct["cash"], 2), pending=acct["pending"])
        results.append(r)
    if state is not None:
        _copy(cfg, root, state)
    rep = {"data_end": str(data[0].dates[-1].date()), "results": results, "errors": errors}
    rep["new_month"] = any("submitted" in r for r in results)
    rep["text"] = text(rep)
    (root / "monthly.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    if state is not None:
        (state / "last_run.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    return rep


def _order_line(o: dict, when: str) -> str:
    side = "買い" if o["side"] == "buy" else "売り"
    q = o["qty"]
    q = f"{q:g}" if isinstance(q, (int, float)) else q
    return f"{o['symbol']} {q}株 {side}{when}"


def text(rep: dict) -> str:
    """通知と実行ページの要約（やさしい日本語）。"""
    rs = rep["results"]
    head = rs[0] if rs else {}
    lines = [f"米国版のペーパー口座（作り物のお金・実際の注文は出していません）。株価は {rep['data_end']} まで、"
             f"判定日 {head.get('signal_date', '?')}"]
    for r in rs:
        ch = r["equity"] / r["capital"] - 1 if r.get("capital") else 0.0
        lines.append(f"・{r['account']}（{NAMES.get(r['strategy'], r['strategy'])}）: 評価額 ${r['equity']:,.0f}"
                     f"（始めの ${r['capital']:,.0f} から {ch:+.1%}）")
        for f in r.get("fills") or []:
            if f.get("status") == "約定":
                lines.append(f"    約定: {_order_line(f, '')} @ ${f['price']:,.2f}（{f['fill_date']} の寄付）")
            else:
                lines.append(f"    {f['symbol']}: {f.get('status')}")
        if "submitted" in r:
            new = r["submitted"]
            lines.append("    新しい注文: " + ("、".join(_order_line(o, "") for o in new) + "（次の営業日の寄付で約定）" if new else "なし"))
        for b in r.get("blocked") or []:
            lines.append(f"    止めた理由: {b}")
        for w in r.get("warnings") or []:
            lines.append(f"    注意: {w}")
    for e in rep["errors"]:
        lines.append(f"・失敗: {e}")
    return "\n".join(lines)


def should_notify(rep: dict) -> bool:
    """新しい月の判定をした実行・約定があった実行・止まった/失敗した実行だけ知らせる（毎月1〜5日の残りの起動は静か）。"""
    return bool(rep["new_month"] or rep["errors"] or any(r.get("fills") or r.get("blocked") for r in rep["results"]))


def notify(rep: dict) -> list[str]:
    try:
        from kabuscout import notify as N
        from kabuscout.config import load_config
        kc = load_config()
        kc.setdefault("notify", {})["macos"] = False
        return N.send_text(kc, "🇺🇸 米国版（ペーパー口座）", rep["text"][:1800])
    except Exception as e:
        log.warning("通知に失敗（口座の記録は保存済み）: %s", e)
        return []


def write_step_summary(rep: dict) -> None:
    p = os.environ.get("GITHUB_STEP_SUMMARY")
    if p:
        with open(p, "a") as f:
            f.write("## 米国版（ペーパー口座）\n\n```\n" + rep["text"] + "\n```\n")


def exit_code(rep: dict) -> int:
    if rep["errors"]:
        return 1
    if rep["results"] and rep["results"][0].get("blocked"):
        return 2
    return 0
