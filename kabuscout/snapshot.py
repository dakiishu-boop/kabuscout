"""学習・検証に使ったデータの指紋（最終日付・行数・SHA256）を記録する（夜間の自律実行 フェーズ3、2026-12-08）。

- 本番の AI の過去ペーパートレード（backtest.run・seed_drawdowns）とゲート（gates）の実行のたびに、入力の表（dataset）の指紋を
  data/data_fingerprints.jsonl に1行足し、ログに出し、試行台帳の行にも書く（ledger.set_data_fp）。
- SHA256 は中身から計算する（日付・銘柄で安定に並べ替えてから pandas の行ハッシュを取る）。保存の形式や圧縮には左右されない。
- 過去の記録と比べる: 前の記録の最終日付までの行だけで指紋を取り直し、前の記録と行数か SHA256 が違えば
  「過去のデータが書き換わった」として警告し、その時の表を data/snapshots/<最終日付>.parquet に保存する（合う時は保存しない）。
  注意（§126 (d)）: 毎日の実行は直近200日のシグナル表を作り直すので、breadth25 などの値が少し変わり、この警告は出やすい。
  保存は最大 MAX_SNAPSHOTS 個まで（古いものから消す）。
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

FP_FILE = "data_fingerprints.jsonl"
SNAP_DIR = "snapshots"
MAX_SNAPSHOTS = 4


def frame_sha256(df: pd.DataFrame) -> str:
    """中身の SHA256。日付・銘柄で安定に並べ替え、列は名前の順に揃えてから行ハッシュを取る（入力の並び順には左右されない）。"""
    keys = [k for k in ("date", "code") if k in df.columns]
    d = df.sort_values(keys, kind="mergesort") if keys else df
    d = d[sorted(d.columns)].reset_index(drop=True)
    h = hashlib.sha256()
    h.update(",".join(map(str, d.columns)).encode())
    h.update(pd.util.hash_pandas_object(d, index=False).to_numpy().tobytes())
    return h.hexdigest()


def fingerprint(df: pd.DataFrame, upto=None) -> dict:
    d = df if upto is None else df[df["date"] <= pd.Timestamp(upto)]
    return dict(last_date=str(pd.Timestamp(d["date"].max()).date()) if len(d) else None, rows=int(len(d)), sha256=frame_sha256(d))


def _dir(cfg: dict) -> Path:
    return Path(cfg["data"]["db_path"]).parent


def history(cfg: dict) -> list[dict]:
    p = _dir(cfg) / FP_FILE
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _save_snapshot(cfg: dict, df: pd.DataFrame, last_date: str) -> str:
    d = _dir(cfg) / SNAP_DIR
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{last_date}.parquet"
    df.to_parquet(p, compression="zstd")
    old = sorted(d.glob("*.parquet"))
    for q in old[:-MAX_SNAPSHOTS]:
        q.unlink()
    return str(p)


def check_and_record(cfg: dict, df: pd.DataFrame, label: str, now: datetime | None = None) -> dict:
    """指紋を取り、前の記録と比べ、記録する。失敗しても本番の処理は止めない（例外は外に出さず警告だけ）。"""
    try:
        from . import ledger
        fp = fingerprint(df)
        rec = dict(created=(now or datetime.now(timezone.utc)).isoformat(timespec="seconds"), label=label,
                   git_commit=ledger.git_commit(), **fp)
        hist = [h for h in history(cfg) if h.get("last_date") and h.get("sha256")]
        prev = [h for h in hist if fp["last_date"] and h["last_date"] <= fp["last_date"]]
        if prev:
            p = prev[-1]
            again = fp if p["last_date"] == fp["last_date"] else fingerprint(df, upto=p["last_date"])
            same = again["rows"] == p["rows"] and again["sha256"] == p["sha256"]
            rec["compared_with"] = dict(created=p.get("created"), label=p.get("label"), last_date=p["last_date"], same=same)
            if not same:
                rec["snapshot"] = _save_snapshot(cfg, df, fp["last_date"])
                log.warning("データの指紋が過去の記録と合いません（%s までの行: 記録 %d行 %s… → 今 %d行 %s…）。表を %s に保存しました",
                            p["last_date"], p["rows"], p["sha256"][:12], again["rows"], again["sha256"][:12], rec["snapshot"])
        with open(_dir(cfg) / FP_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        ledger.set_data_fp(fp)
        log.info("データの指紋（%s）: 最終日 %s・%d行・SHA256 %s", label, fp["last_date"], fp["rows"], fp["sha256"])
        return rec
    except Exception as e:  # 記録の失敗で本番を止めない
        log.warning("データの指紋の記録に失敗: %s", e)
        return {}
