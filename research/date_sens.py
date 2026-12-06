"""AI の日付への敏感さ（ジャーナル §115、spec: docs/superpowers/specs/2026-12-06-ai-date-sensitivity-criteria-design.md）。

本番と同じ形（3つの種の平均・2019年に100万円で開始）の過去ペーパートレードを、
「ふつうの取引日を102日外す」×「種の組」の格子で揺らし、
「S&P500 を持つだけに勝つか」「最大下落が2段目の線を超えないか」の答えが変わらないかを判定する。

本番には触らない。作ったものは data/research_cache/date_sens/ の下にだけ置く。
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

# 結果はいつもメインの作業フォルダの data/ に置く（git の worktree から動かしても、再起動しても消えない場所）
HOME = ROOT.parents[2] if ROOT.parent.name == "worktrees" else ROOT
OUT = HOME / "data/research_cache/date_sens"
SNAP = OUT / "snap"
FIX_MERGED = "2026-12-06T08:39:00+09:00"  # 休場日の修正（§111、PR #44）がマージされた時刻
STOP_MARGIN = 0.10  # §113: 2段目 = 過去の最悪の最大下落 + 10ポイント


def write_json(path: Path, obj: dict) -> None:
    """一時ファイルに書いてから名前を変える（途中で止まっても書きかけが残らない）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


def fingerprint(snap: Path) -> str:
    """データの写しの指紋（§111 の fp.py と同じ材料）。"""
    d = snap / "data"
    files = sorted(list((d / "prices").glob("*.parquet")) + [p for p in d.glob("*.parquet") if p.name != "pool.parquet"]
                   + [p for p in (d / "edinet").rglob("*") if p.is_file()] + [p for p in (d / "jquants").rglob("*") if p.is_file()]
                   + [d / "strategy_params.json", snap / "config.yaml"])
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(snap)).encode())
        h.update(hashlib.sha256(p.read_bytes()).digest())
    with sqlite3.connect(f"file:{d / 'kabuscout.db'}?mode=ro", uri=True) as con:
        u = pd.read_sql("SELECT code, sector33 FROM universe ORDER BY code", con)
    h.update(pd.util.hash_pandas_object(u, index=False).values.tobytes())
    return h.hexdigest()[:16]


def stop_line(backtest_json: Path, created: str, fixed_after: str = FIX_MERGED) -> dict:
    """2段目の線（§113）。created は backtest.json が作られた時刻（バックアップの、そのファイルを最後に変えた commit の時刻）。
    休場日の修正より前に作られたものなら止める（spec §4: 修正後に作り直した値だけを使う）。"""
    if pd.Timestamp(created) < pd.Timestamp(fixed_after):
        raise SystemExit(f"backtest.json は {created} 作成で、休場日の修正（{fixed_after}）より前です。作り直してから始めてください")
    bt = json.loads(Path(backtest_json).read_text())
    review = -float(bt["stats"]["ai"]["max_dd"])
    return dict(line=review + STOP_MARGIN, review=review, created=created, data_end=bt.get("end"))


def freeze(path: Path, values: dict) -> dict:
    """始める日の固定値を書く。既にあれば読むだけ（結果を見たあとで線を動かさない）。"""
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text())
    write_json(path, values)
    return values
