"""学習・検証に使ったデータの指紋（最終日付・行数・SHA256）を記録する（夜間の自律実行 フェーズ3、2026-12-08）。

- 本番（毎日の実行・過去ペーパートレード・止める線の種）: log_fp がログに data_cutoff・data_rows・data_sha256 を出し、
  試行台帳の行にも書く。ファイルは書かない（ユーザーの決定 2026-12-08: 挙動は変えない）。
- 研究用のゲート（gates）: check_and_record が入力の表の指紋を data/data_fingerprints.jsonl に1行足し、ログと台帳にも書く。
- SHA256 は中身から計算する（日付・銘柄で安定に並べ替えてから pandas の行ハッシュを取る）。保存の形式や圧縮には左右されない。
- 過去の記録と比べる: 前の記録の最終日付までの行だけで「入力の指紋」（売買の結果の列 OUTCOME_COLS と "_" で始まる作業用の列を
  除いた SHA256。結果は翌日以降に埋まるので、比べると毎日違ってしまう）を取り直し、前の記録と行数か入力の指紋が違えば
  「過去のデータが書き換わった」として警告し、その時の表を data/snapshots/<最終日付>.parquet に保存する（合う時は保存しない）。
  同じ最終日付どうしなら、全部の列の SHA256 で比べる。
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
# 結果が後から埋まる列（learner.label が付ける。約定値も翌営業日に決まる）
OUTCOME_COLS = ("entry", "tp", "sl", "label", "ret", "exit_days", "complete")
_MEMO: dict = {}


def frame_sha256(df: pd.DataFrame) -> str:
    """中身の SHA256。日付・銘柄で安定に並べ替え、列は名前の順に揃えてから行ハッシュを取る（入力の並び順には左右されない）。"""
    keys = [k for k in ("date", "code") if k in df.columns]
    d = df.sort_values(keys, kind="mergesort") if keys else df
    d = d[sorted(d.columns)].reset_index(drop=True)
    h = hashlib.sha256()
    h.update(",".join(map(str, d.columns)).encode())
    h.update(pd.util.hash_pandas_object(d, index=False).to_numpy().tobytes())
    return h.hexdigest()


def inputs_only(df: pd.DataFrame) -> pd.DataFrame:
    return df[[c for c in df.columns if c not in OUTCOME_COLS and not str(c).startswith("_")]]


def fingerprint(df: pd.DataFrame, upto=None) -> dict:
    """sha256: 全部の列、inputs_sha256: 結果の列を除いた列（過去の行が書き換わったかの比較に使う）。"""
    d = df if upto is None else df[df["date"] <= pd.Timestamp(upto)]
    return dict(last_date=str(pd.Timestamp(d["date"].max()).date()) if len(d) else None, rows=int(len(d)),
                sha256=frame_sha256(d), inputs_sha256=frame_sha256(inputs_only(d)))


def log_fp(df: pd.DataFrame, label: str) -> dict:
    """本番の実行ログに data_cutoff・data_rows・data_sha256 を1行出し、以後の台帳の行にも付ける。ファイルは書かない
    （ユーザーの決定 2026-12-08: 挙動は変えない）。毎回計算する（全部の列の SHA256 だけ。83万行で約2秒）。失敗しても止めない。"""
    from . import ledger
    try:
        fp = dict(last_date=str(pd.Timestamp(df["date"].max()).date()) if len(df) else None, rows=int(len(df)),
                  sha256=frame_sha256(df))
        ledger.set_data_fp(fp)
        log.info("data_cutoff=%s data_rows=%d data_sha256=%s（%s）", fp["last_date"], fp["rows"], fp["sha256"], label)
        return fp
    except Exception as e:
        ledger.set_data_fp(None)
        log.warning("データの指紋の計算に失敗: %s", e)
        return {}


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
    """指紋を取り、前の記録と比べ、記録する。失敗しても本番の処理は止めない（例外は外に出さず警告だけ）。
    同じ表（同じオブジェクト・同じ行数）で同じ実行の中で2回目以降に呼ばれたら、計算も記録もしない。"""
    from . import ledger
    key = (id(df), len(df), label)
    if key in _MEMO:
        ledger.set_data_fp(_MEMO[key])
        return {}
    try:
        fp = fingerprint(df)
        rec = dict(created=(now or datetime.now(timezone.utc)).isoformat(timespec="seconds"), label=label,
                   git_commit=ledger.git_commit(), **fp)
        hist = [h for h in history(cfg) if h.get("last_date") and h.get("sha256")]
        prev = [h for h in hist if fp["last_date"] and h["last_date"] <= fp["last_date"]]
        if prev:
            p = prev[-1]
            if p["last_date"] == fp["last_date"]:
                same, kind, mine, theirs = fp["rows"] == p["rows"] and fp["sha256"] == p["sha256"], "sha256", fp, p
            else:
                again = fingerprint(df, upto=p["last_date"])
                ref = p.get("inputs_sha256")
                same = ref is None or (again["rows"] == p["rows"] and again["inputs_sha256"] == ref)
                kind, mine, theirs = "inputs_sha256", again, p
            rec["compared_with"] = dict(created=p.get("created"), label=p.get("label"), last_date=p["last_date"], same=same, by=kind)
            if not same:
                log.warning("データの指紋が過去の記録と合いません（%s までの行、%s: 記録 %d行 %s… → 今 %d行 %s…）",
                            p["last_date"], kind, theirs["rows"], str(theirs.get(kind))[:12], mine["rows"], str(mine.get(kind))[:12])
                try:
                    rec["snapshot"] = _save_snapshot(cfg, df, fp["last_date"])
                    log.warning("その時の表を %s に保存しました", rec["snapshot"])
                except Exception as e:
                    log.warning("表の保存に失敗: %s", e)
        with open(_dir(cfg) / FP_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        ledger.set_data_fp(fp)
        _MEMO.clear()
        _MEMO[key] = fp
        log.info("データの指紋（%s）: 最終日 %s・%d行・SHA256 %s", label, fp["last_date"], fp["rows"], fp["sha256"])
        return rec
    except Exception as e:  # 記録の失敗で本番を止めない
        ledger.set_data_fp(None)
        log.warning("データの指紋の記録に失敗: %s", e)
        return {}
