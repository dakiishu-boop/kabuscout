"""試行台帳（trial ledger）。戦略検証ゲート（research/gates.py）の選択バイアスの補正（DSR）に使う。

研究ループが条件を1つ評価するたびに、合否に関わらず1行ずつ trials.jsonl に追記する。
N（試した数）= これまでの試行数（historical_trials.json、台帳を始める前の数）＋ 台帳の行数。
相関があっても割り引かず、保守的に数える。

台帳の置き場所は data/trials.jsonl（data/ は GitHub Actions のキャッシュに残る。repo の research/ に書くと
実行のたびに消えるため）。環境変数 KABUSCOUT_TRIALS で差し替えられる。

日次の系列は「資金の制約を外した簡易版」: 保有中の取引それぞれの毎日の損益（終値で時価を測る。往復コストは決済の日に引く）の
平均をその日の損益とする（保有が無い日は 0）。本番の口座（backtest.simulate）とは違うので、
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
def trade_steps(entry, closes, exit_days, ret, cost: float) -> np.ndarray:
    """1取引ごとの毎日の損益（H×n、保有していない日は NaN）。毎日の終値で時価を測る（含み損益の動きをそのまま使う）。
    entry: 約定値（シグナルの翌営業日の寄付）、closes: 約定日から H 日分の終値（H×n）、exit_days: 何日目に決済したか
    （1 = 約定した日）、ret: 1取引の損益（決済値 = entry×(1+ret)）。往復コストは決済の日にまとめて引く。
    損益をならして配ると日ごとの値が似通って Sharpe と t が実際より大きく出る（エッジの無い乱数で t>3 が約3%）ので、この形にした。"""
    c = np.array(closes, dtype="float64", copy=True)
    H, n = c.shape
    e = np.asarray(entry, dtype="float64")
    x = np.asarray(exit_days, dtype="float64")
    r = np.asarray(ret, dtype="float64")
    # 終値が欠けた日は前の日の値のまま（前の日も無ければ約定値）
    prev = e.copy()
    for k in range(H):
        c[k] = np.where(np.isfinite(c[k]), c[k], prev)
        prev = c[k]
    ok = np.isfinite(e) & (e > 0) & np.isfinite(x) & (x >= 1) & (x <= H) & np.isfinite(r)
    xi = np.where(ok, x, 1).astype(np.int64)
    cols = np.arange(n)
    c[xi - 1, cols] = np.where(ok, e * (1 + r), c[xi - 1, cols])  # 決済の日は決済値
    before = np.vstack([e[None, :], c[:-1]])
    steps = c / before - 1
    k = np.arange(1, H + 1)[:, None]
    held = ok[None, :] & (k <= xi[None, :])
    steps = np.where(held, steps, np.nan)
    steps[xi - 1, cols] = np.where(ok, steps[xi - 1, cols] - cost, np.nan)
    return steps


def daily_from_steps(entry_idx, steps, n_days: int) -> np.ndarray:
    """資金の制約を外した日次の損益（長さ n_days）: その日に保有中の取引の毎日の損益の平均（保有が無い日は 0）。
    entry_idx: 約定日の暦の番号、steps: trade_steps の結果（H×n）。"""
    s = np.asarray(steps, dtype="float64")
    H = s.shape[0]
    day = np.asarray(entry_idx, dtype=np.int64)[None, :] + np.arange(H)[:, None]
    ok = np.isfinite(s) & (day >= 0) & (day < n_days)
    tot = np.bincount(day[ok], weights=s[ok], minlength=n_days)[:n_days]
    cnt = np.bincount(day[ok], minlength=n_days)[:n_days]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)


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


# kind: trial（新しい試行。N と V に数える）／ bugfix_rerun（バグ修正のやり直し）・eval_variant（計算方法の比べ）・
# robustness_run（同じ設定の運の幅）は記録だけで N にも V にも数えない（ユーザーの指示、2026-12-07）。
# kind の無い古い行は trial とみなす。
NOT_COUNTED = ("bugfix_rerun", "eval_variant", "robustness_run")
KINDS = ("trial",) + NOT_COUNTED


def counted(r: dict) -> bool:
    return r.get("kind") not in NOT_COUNTED  # 知らない kind も数える（保守的）


_DATA_FP: dict = {}


def set_data_fp(fp: dict | None) -> None:
    """この実行で使ったデータの指紋（snapshot.check_and_record が呼ぶ）。以後の台帳の行に data として書く。"""
    _DATA_FP.clear()
    if fp:
        _DATA_FP.update(fp)


def trial_row(strategy_name: str, params, data_range, n_trades: int, stats: dict, verdict: str = "untested",
              failed_gate: str | None = None, source: str = "", now: datetime | None = None,
              kind: str = "trial", original_id: str | None = None) -> dict:
    """kind は KINDS のどれか。trial 以外は N に数えない（bugfix_rerun は original_id に元の試行の id）。"""
    if kind not in KINDS:
        raise ValueError(f"kind は {KINDS} のどれか: {kind}")
    now = now or datetime.now(timezone.utc)
    extra = dict(kind=kind) if original_id is None else dict(kind=kind, original_id=original_id)
    return dict(**extra,id=uuid.uuid4().hex[:16], timestamp=now.isoformat(timespec="seconds"), strategy_name=strategy_name,
                params=params, data_range=list(data_range) if data_range else None, n_trades=int(n_trades),
                sharpe_daily=stats.get("sharpe_daily"), sharpe_annual=stats.get("sharpe_annual"), t_stat=stats.get("t_stat"),
                verdict=verdict, failed_gate=failed_gate, git_commit=git_commit(), source=source,
                n_days=stats.get("n_days"), **({"data": dict(_DATA_FP)} if _DATA_FP else {}))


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
    skipped = sum(not counted(r) for r in rows)
    rows = [r for r in rows if counted(r)]
    acc = 0
    if con is not None:
        try:
            q = ",".join("?" * len(ACCOUNT_KEYS))
            acc = int(con.execute(f"SELECT COALESCE(SUM(trials),0) FROM research_log WHERE run_at > ? AND strategy IN ({q})",
                                  (hist["research_log_cutoff"], *ACCOUNT_KEYS)).fetchone()[0])
        except Exception as e:
            log.warning("research_log が読めません（口座の研究の数を足さずに数えます）: %s", e)
    return dict(historical=h, ledger=len(rows), account_after_cutoff=acc, not_counted=skipped, N=h + len(rows) + acc)


# ---------------------------------------------------------------- V だけが読まない行（ジャーナル §165、ユーザーの決定 2026-12-23）
# 壊れた行の id の一覧（research/ledger_exclusions/*.json）。行は台帳に残し、N には今までどおり数える。
# 一覧が読めない・形がおかしいときは判定を止める（VExclusionError）。一覧にあって台帳に無い id はエラーにしない（数を記録する）。
V_EXCLUDE_DIR = ROOT / "research" / "ledger_exclusions"


class VExclusionError(RuntimeError):
    """V から外す行の一覧が読めない。G7 の判定を止める。"""


def _exclude_dir() -> Path:
    return Path(os.environ.get("KABUSCOUT_V_EXCLUDE_DIR") or V_EXCLUDE_DIR)


def v_exclusions() -> tuple[set[str], list[str]]:
    """V から外す行の id と、読んだファイル名。フォルダかファイルが読めない・count と id の数が合わないときは VExclusionError。"""
    d = _exclude_dir()
    files = sorted(d.glob("*.json")) if d.is_dir() else []
    if not files:
        raise VExclusionError(f"V から外す行の一覧が見つかりません: {d}")
    ids: set[str] = set()
    for f in files:
        try:
            j = json.loads(f.read_text(encoding="utf-8"))
            got = [str(x) for x in j["ids"]]
        except Exception as e:
            raise VExclusionError(f"V から外す行の一覧が読めません: {f.name}: {e}") from e
        if int(j.get("count", -1)) != len(got) or len(set(got)) != len(got):
            raise VExclusionError(f"V から外す行の一覧の数が合いません: {f.name}（count={j.get('count')}、id {len(got)} 個）")
        ids.update(got)
    return ids, [f.name for f in files]


def v_exclusion_info(rows: list[dict]) -> dict:
    """判定の記録に書く: 一覧の id の数・台帳で外した行の数・一覧にあって台帳に無い数。"""
    ids, files = v_exclusions()
    have = {str(r.get("id")) for r in rows}
    found = len(ids & have)
    if found < len(ids):
        log.warning("V から外す一覧の id のうち %d 個が台帳にありません（エラーにはしない）", len(ids) - found)
    return dict(files=files, listed=len(ids), excluded=found, missing=len(ids) - found)


def sharpe_variance(rows: list[dict]) -> tuple[float | None, int]:
    """台帳の全試行の「日次 Sharpe」の分散（年率は混ぜない）と、その計算に使った行数。
    V から外す一覧（§165）の行は読まない（N には数える）。一覧が読めなければ VExclusionError で止まる。"""
    ex, _ = v_exclusions()
    rows = [r for r in rows if str(r.get("id")) not in ex]
    x = np.array([r["sharpe_daily"] for r in rows if r.get("sharpe_daily") is not None and counted(r)], dtype="float64")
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

    def add(self, strategy_name: str, params, sig_dates, steps, source: str) -> None:
        """sig_dates: シグナル日（約定はその翌営業日）。steps: trade_steps の結果（選ばれて結果の確定した取引だけ）。"""
        if not self.ok:
            return
        try:
            sd = np.asarray(sig_dates, dtype="datetime64[ns]")
            didx = np.searchsorted(self.cal, sd)
            daily = daily_from_steps(didx + 1, steps, self.n)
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
