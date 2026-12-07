"""試行台帳（trial ledger）。戦略検証ゲート（research/gates.py）の選択バイアスの補正（DSR）に使う。

研究ループが条件を1つ評価するたびに、合否に関わらず1行ずつ trials.jsonl に追記する。
N（試した数）= これまでの試行数（historical_trials.json、台帳を始める前の数）＋ 台帳の行数。
相関があっても割り引かず、保守的に数える。

台帳の置き場所は data/trials.jsonl（data/ は GitHub Actions のキャッシュに残る。repo の research/ に書くと
実行のたびに消えるため）。環境変数 KABUSCOUT_TRIALS で差し替えられる。

日次の系列は「資金の制約を外した簡易版」: 1取引の損益（コスト控除後）を保有日数で均等に割って毎日に配り、
その日に保有中の取引の平均をその日の損益とする（保有が無い日は 0）。本番の口座（backtest.simulate）とは違うので、
最後に残った候補だけ正式な simulate で確かめ直す（ユーザーの選択、2026-12-07）。

台帳への書き込みに失敗しても、研究ループは止めない（record は例外を外に出さない）。
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ROOT / "research" / "historical_trials.json"
FIELDS = ("id", "timestamp", "strategy_name", "params", "data_range", "n_trades", "sharpe_daily", "sharpe_annual",
          "t_stat", "verdict", "failed_gate", "git_commit")
_COMMIT: dict = {}


def path(cfg: dict | None = None) -> Path:
    env = os.environ.get("KABUSCOUT_TRIALS")
    if env:
        return Path(env)
    if cfg is not None:
        return Path(cfg["data"]["db_path"]).parent / "trials.jsonl"
    return ROOT / "data" / "trials.jsonl"


def git_commit() -> str | None:
    if "sha" not in _COMMIT:
        sha = os.environ.get("GITHUB_SHA")
        if not sha:
            try:
                sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                     timeout=10).stdout.strip() or None
            except Exception:
                sha = None
        _COMMIT["sha"] = sha
    return _COMMIT["sha"]


# ---------------------------------------------------------------- 簡易版の日次系列
def daily_returns(entry_idx, hold_days, net, n_days: int) -> np.ndarray:
    """資金の制約を外した日次の損益（長さ n_days）。
    entry_idx: 約定日（シグナルの翌営業日）の暦の番号、hold_days: 保有日数（1以上）、net: 1取引のコスト控除後の損益。
    1取引は entry_idx から hold_days 日間、毎日 net/hold_days を生む。その日に保有中の取引の平均がその日の損益。"""
    e = np.asarray(entry_idx, dtype=np.int64)
    h = np.maximum(np.asarray(hold_days, dtype=np.int64), 1)
    r = np.asarray(net, dtype="float64")
    ok = np.isfinite(r) & (e >= 0) & (e < n_days)
    e, h, r = e[ok], h[ok], r[ok]
    end = np.minimum(e + h, n_days)
    m = n_days + 1
    contrib = np.bincount(e, weights=r / h, minlength=m) - np.bincount(end, weights=r / h, minlength=m)
    count = np.bincount(e, minlength=m).astype("float64") - np.bincount(end, minlength=m)
    s, c = np.cumsum(contrib)[:n_days], np.cumsum(count)[:n_days]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(c > 0.5, s / np.maximum(c, 1.0), 0.0)
    return out


def series_stats(daily: np.ndarray) -> dict:
    """日次 Sharpe（年率化しない）・年率 Sharpe（×√252）・t（日次 Sharpe × √T ≈ 年率 Sharpe × √年数）。
    系列は最初の取引の日から最後の取引の終わりまでに切る（前後の何も無い期間で薄めない）。"""
    d = np.asarray(daily, dtype="float64")
    nz = np.flatnonzero(d != 0)
    if len(nz) == 0:
        return dict(sharpe_daily=None, sharpe_annual=None, t_stat=None, n_days=0)
    d = d[nz[0]:nz[-1] + 1]
    T = len(d)
    sd = d.std(ddof=1) if T > 1 else 0.0
    if not np.isfinite(sd) or sd <= 0:
        return dict(sharpe_daily=None, sharpe_annual=None, t_stat=None, n_days=T)
    sr = float(d.mean() / sd)
    return dict(sharpe_daily=sr, sharpe_annual=sr * float(np.sqrt(252)), t_stat=sr * float(np.sqrt(T)), n_days=T)


def trial_row(strategy_name: str, params, data_range, n_trades: int, stats: dict, verdict: str = "untested",
              failed_gate: str | None = None, source: str = "", now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    return dict(id=uuid.uuid4().hex[:16], timestamp=now.isoformat(timespec="seconds"), strategy_name=strategy_name,
                params=params, data_range=list(data_range) if data_range else None, n_trades=int(n_trades),
                sharpe_daily=stats.get("sharpe_daily"), sharpe_annual=stats.get("sharpe_annual"), t_stat=stats.get("t_stat"),
                verdict=verdict, failed_gate=failed_gate, git_commit=git_commit(), source=source,
                n_days=stats.get("n_days"))


def append(rows: list[dict], cfg: dict | None = None) -> int:
    """行をまとめて追記する。書けた行数を返す（失敗は 0。例外は外に出さない）。"""
    if not rows:
        return 0
    try:
        p = path(cfg)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, default=_jsonable) + "\n")
        return len(rows)
    except Exception as e:  # 研究ループを止めない
        log.warning("試行台帳への書き込みに失敗（研究は続行）: %s", e)
        return 0


def _jsonable(x):
    if isinstance(x, np.generic):
        return x.item()
    return str(x)


def read(cfg: dict | None = None) -> list[dict]:
    p = path(cfg)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:  # 書きかけの最後の行など
            log.warning("試行台帳の壊れた行を飛ばしました")
    return out


def historical() -> dict:
    return json.loads(HISTORICAL.read_text(encoding="utf-8"))


ACCOUNT_KEYS = ("_gate", "_portfolio", "_model", "_features", "_specialists", "_weak_consensus")


def n_trials(cfg: dict | None = None, rows: list[dict] | None = None, con=None) -> dict:
    """N = historical_trials + 台帳の行数（相関で割り引かない）。
    con を渡すと、台帳に行を書かない口座の形・AIの設定の研究（ACCOUNT_KEYS）の cutoff より後の試行数を research_log から足す。"""
    hist = historical()
    h = int(hist["historical_trials"])
    rows = read(cfg) if rows is None else rows
    acc = 0
    if con is not None:
        try:
            q = ",".join("?" * len(ACCOUNT_KEYS))
            acc = int(con.execute(f"SELECT COALESCE(SUM(trials),0) FROM research_log WHERE run_at > ? AND strategy IN ({q})",
                                  (hist["research_log_cutoff"], *ACCOUNT_KEYS)).fetchone()[0])
        except Exception as e:
            log.warning("research_log が読めません（口座の研究の数を足さずに数えます）: %s", e)
    return dict(historical=h, ledger=len(rows), account_after_cutoff=acc, N=h + len(rows) + acc)


def sharpe_variance(rows: list[dict]) -> tuple[float | None, int]:
    """台帳の全試行の「日次 Sharpe」の分散（年率は混ぜない）と、その計算に使った行数。"""
    x = np.array([r["sharpe_daily"] for r in rows if r.get("sharpe_daily") is not None], dtype="float64")
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return None, int(len(x))
    return float(x.var(ddof=1)), int(len(x))


# ---------------------------------------------------------------- 研究ループからの記録
class Recorder:
    """研究ループの1回分の試行をためて、まとめて書く。どこで失敗しても研究ループは止めない。"""

    def __init__(self, cfg: dict, dates, cost: float):
        self.cfg, self.cost, self.rows, self.ok = cfg, float(cost), [], True
        try:
            d = np.asarray(sorted(set(np.asarray(dates, dtype="datetime64[ns]"))))
            self.cal = d
            self.n = len(d)
        except Exception as e:
            log.warning("試行台帳の準備に失敗（研究は続行）: %s", e)
            self.ok = False

    def _range(self, didx):
        return [str(self.cal[int(didx.min())])[:10], str(self.cal[int(didx.max())])[:10]] if len(didx) else None

    def add(self, strategy_name: str, params, sig_dates, hold_days, net, source: str) -> None:
        """sig_dates: シグナル日（約定はその翌営業日）。hold_days・net: 選ばれた（結果の確定した）取引だけ。"""
        if not self.ok:
            return
        try:
            sd = np.asarray(sig_dates, dtype="datetime64[ns]")
            didx = np.searchsorted(self.cal, sd)
            daily = daily_returns(didx + 1, np.asarray(hold_days, dtype="float64"), net, self.n)
            st = series_stats(daily)
            self.rows.append(trial_row(strategy_name, params, self._range(didx), len(didx), st, source=source))
        except Exception as e:
            log.warning("試行台帳の計算に失敗（研究は続行）: %s", e)

    def flush(self) -> int:
        rows, self.rows = self.rows, []
        n = append(rows, self.cfg) if self.ok else 0
        if n:
            log.info("試行台帳に %d 行を追記（%s）", n, path(self.cfg))
        return n
