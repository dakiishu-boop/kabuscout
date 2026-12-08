"""資金100万円で実際に売買することを見越したリスク管理（ペーパートレードと過去ペーパートレードで共通）。

- 株数は100株単位（単元）。買えない値段の銘柄は飛ばして次の候補へ
- 1銘柄に入れる金額は「資金 ÷ 同時保有数」まで
- さらに、損切になったときの損失が資金の2%を超えないように株数を減らす（値動きの荒い銘柄・損切幅の広い戦略で効く）。
  窓を開けて損切ラインを飛び越えると、これより大きく負けることはある
- 信用取引は使わない（現物のみ）。手数料は主要ネット証券の国内株現物の無料プランを想定し、気配差・滑りを research.cost で差し引く

検証（ジャーナル ラウンド8）: 「損切時の損失を資金の1%に揃える」方式は、損切幅の広い決算好反応などを小さく買うことになり年率が下がった。
資金が減ったらリスクを段階的に減らす方式も年率を大きく下げ、最大下落は縮まなかったので採用していない。
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def order_shares(acc: dict, equity: float, cash: float, price: float, stop_dist: float, slot: float) -> int:
    """買う株数（単元の倍数）。0 なら見送り。slot = 1銘柄に入れる上限額、stop_dist = 損切までの値幅（円）。"""
    lot = acc["lot_size"]
    if not (price > 0):
        return 0
    n = min(slot, cash) / price
    if acc.get("risk_per_trade") and stop_dist > 0:
        n = min(n, equity * acc["risk_per_trade"] / stop_dist)
    return int(n // lot) * lot


def size_mult(tiers, agreement) -> float:
    """自信（3つのモデルの合意）で買う量を変える倍率（比較用の口座 paper_conf と過去の検証で共通。ジャーナル 82・83）。
    tiers = [[合意の下限, 倍率], ...]。当てはまる段のうち下限が一番高いものの倍率。段が無い・合意が分からない・どれにも届かないときは 1。"""
    try:
        a = float(agreement)
    except (TypeError, ValueError):
        return 1.0
    if not tiers or a != a:
        return 1.0
    hit = [(float(lo), float(m)) for lo, m in tiers if a >= float(lo)]
    return max(hit)[1] if hit else 1.0


def sized(acc: dict, mult: float) -> dict:
    """倍率を「損切時の損失の上限」に掛けた口座の設定。1銘柄の上限額（slot）にも同じ倍率を掛けて order_shares に渡す。"""
    return acc if mult == 1.0 else {**acc, "risk_per_trade": (acc.get("risk_per_trade") or 0) * mult}


TICK = "tse"  # 呼値の表。米国株の研究（kabuscout/us.py）では "us"（1セント）


def tick_size(price):
    """東証の呼値の単位（標準の表。TOPIX100 の銘柄はもっと細かいが、ここでは保守的に標準の表を使う）。配列でも可。"""
    import numpy as np
    p = np.asarray(price, dtype="float64")
    if TICK == "us":
        return np.full_like(p, 0.01)
    return np.select([p <= 3000, p <= 5000, p <= 30000, p <= 50000, p <= 300000],
                     [1.0, 5.0, 10.0, 50.0, 100.0], default=500.0)


STOP_MARGIN = 0.10   # 2段目は1段目（過去の最悪）からこれだけ深い所（§113）
FALLBACK_REVIEW = 0.35  # 過去の検証がまだ無いときの1段目


PROPOSAL_FILE = "stop_lines_proposal.json"  # 自動計算の線（提案。本番の線には使わない）


def stop_lines(cfg: dict) -> tuple[float, float]:
    """本番の止める線（正の数、1段目・2段目）。ユーザーの決定（2026-12-08）: config.yaml の paper_trading.stop_lines_fixed の
    固定値だけを使い、変えるのは人が承認した PR だけ。計算結果（backtest.json・stop_seeds.json）は読まない。
    固定値が無ければ止まる（自動計算に戻さない）。自動計算は提案用の stop_lines_auto・write_proposal だけ"""
    fx = (cfg.get("paper_trading") or {}).get("stop_lines_fixed")
    if not fx:
        raise ValueError("config.yaml の paper_trading.stop_lines_fixed（本番の止める線）がありません")
    return float(fx["review"]), float(fx["stop"])


def write_proposal(cfg: dict) -> dict | None:
    """自動計算の線を data/stop_lines_proposal.json に提案として書く（本番の線は変えない）。失敗しても止めない"""
    import json
    from datetime import datetime, timezone
    try:
        review, stop = stop_lines_auto(cfg)
        try:
            cur = stop_lines(cfg)
        except ValueError:
            cur = (None, None)
        out = dict(created=datetime.now(timezone.utc).isoformat(timespec="seconds"), proposal=dict(review=review, stop=stop),
                   production=dict(review=cur[0], stop=cur[1]), fixed=bool((cfg.get("paper_trading") or {}).get("stop_lines_fixed")),
                   note="提案のみ。本番の線は config.yaml の paper_trading.stop_lines_fixed（人が承認した PR だけで変える）")
        (cfg["data"]["db_path"].parent / PROPOSAL_FILE).write_text(json.dumps(out, ensure_ascii=False, indent=1))
        log.info("止める線の提案（自動計算）: 1段目 %.1f%%・2段目 %.1f%%（本番の線は %s・%s のまま）",
                 review * 100, stop * 100, cur[0], cur[1])
        return out
    except Exception as e:
        log.warning("止める線の提案の書き出しに失敗: %s", e)
        return None


def stop_lines_auto(cfg: dict) -> tuple[float, float]:
    """自動計算の止める線を2段で返す（正の数、ジャーナル §113。12/8 からは提案用。本番は stop_lines の固定値）。
    1段目 review: 過去ペーパートレードの最大下落（過去の最悪）。複数の種の最悪（stop_seeds.json、§117）があれば深い方。
    ここまで来たら通知して見直す。売買は続ける
    2段目 stop: 1段目＋10ポイント。過去の最悪を大きく超えた想定外。実際の資金なら新規の買いを止める"""
    import json
    d = cfg["data"]["db_path"].parent
    try:
        review = -float(json.loads((d / "backtest.json").read_text())["stats"]["ai"]["max_dd"])
    except Exception:
        review = 0.0
    # §117: 複数の種の最悪（stop_seeds.json）があれば、それと本番の1回の深い方。シグナル表の版が変わったら古い値は使わない
    try:
        from .pool import POOL_VERSION
        s = json.loads((d / "stop_seeds.json").read_text())
        if s.get("pool_version") == POOL_VERSION:
            review = max(review, -float(s["worst_dd"]))
    except Exception:
        pass
    if not review > 0:
        review = FALLBACK_REVIEW
    return review, review + STOP_MARGIN


def stop_review_threshold(cfg: dict) -> float:
    """2段目（止める線）。前の名前のまま残す"""
    return stop_lines(cfg)[1]
