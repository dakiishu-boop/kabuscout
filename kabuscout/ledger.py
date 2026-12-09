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
              kind: str = "trial", original_id: str | None = None, family: str | None = None) -> dict:
    """kind は KINDS のどれか。trial 以外は N に数えない（bugfix_rerun は original_id に元の試行の id）。
    family: 系統（§132）。省くと strategy_name と source から割り当てる（割り当てられなければ書かない）。"""
    if kind not in KINDS:
        raise ValueError(f"kind は {KINDS} のどれか: {kind}")
    now = now or datetime.now(timezone.utc)
    extra = dict(kind=kind) if original_id is None else dict(kind=kind, original_id=original_id)
    return dict(**extra,id=uuid.uuid4().hex[:16], timestamp=now.isoformat(timespec="seconds"), strategy_name=strategy_name,
                params=params, data_range=list(data_range) if data_range else None, n_trades=int(n_trades),
                sharpe_daily=stats.get("sharpe_daily"), sharpe_annual=stats.get("sharpe_annual"), t_stat=stats.get("t_stat"),
                verdict=verdict, failed_gate=failed_gate, git_commit=git_commit(), source=source,
                n_days=stats.get("n_days"), **({"data": dict(_DATA_FP)} if _DATA_FP else {}),
                **({"family": fam} if (fam := family or family_of(dict(strategy_name=strategy_name, source=source))) else {}))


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


def n_trials(cfg: dict | None = None, rows: list[dict] | None = None, con=None, family=None) -> dict:
    """N = historical_trials + 台帳の行数（相関で割り引かない）。
    con を渡すと、台帳に行を書かない口座の形・AIの設定の研究（ACCOUNT_KEYS）の cutoff より後の試行数を research_log から足す。
    family（§132）を渡すと系統の中で数える（n_family。リストなら系統ごとの和）。省くと今までの数え方。"""
    if family is not None:
        return n_family(family, cfg=cfg, rows=rows, con=con)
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


def _variance(rows: list[dict]) -> tuple[float | None, int]:
    x = np.array([r["sharpe_daily"] for r in rows if r.get("sharpe_daily") is not None and counted(r)], dtype="float64")
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return None, int(len(x))
    return float(x.var(ddof=1)), int(len(x))


def sharpe_variance(rows: list[dict], family=None):
    """台帳の全試行の「日次 Sharpe」の分散（年率は混ぜない）と、その計算に使った行数。
    family（§132）を渡すと、その系統（リストなら系統の和）の行だけで分散を出し、(V, 行数, v_source) を返す。
    V を測るための行（v_sample）も V には入れる。MIN_V_ROWS 行に満たなければ全体の V で代え、v_source=fallback_global。"""
    if family is None:
        return _variance(rows)
    fams = _families(family)
    V, n = _variance([r for r in rows if _member(r, fams)])
    if V is None or n < MIN_V_ROWS:
        Vg, ng = _variance(rows)
        return Vg, ng, "fallback_global"
    return V, n, "family"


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


# ---------------------------------------------------------------- 系統ごとの N と V（ジャーナル §132、ユーザーの決定 2026-12-09）
# 系統: rule:<戦略名>（売買ルールの条件）・plan（手仕舞いの形）・account（口座の形）・ai（AI の設定と特徴量）。
# 同じ (系統, strategy_name, params) は1回。V を測るためだけの行（source=gates:v_sample）は N に入れない。
MIN_V_ROWS = 30
V_SAMPLE_SOURCE = "gates:v_sample"
_ACCOUNT = ("_gate", "_portfolio", "_weak_consensus")
_AI = ("_model", "_features", "_specialists", "production_ai")
_WARNED: set = set()


def _families(family) -> list[str]:
    return [family] if isinstance(family, str) else list(dict.fromkeys(family))


def rule_names() -> set[str]:
    try:
        return {k.split(":", 1)[1] for k in historical()["families"]["distinct"] if k.startswith("rule:")}
    except Exception:
        return set()


def family_of(r: dict) -> str | None:
    """行の系統。family があればそれ（組み合わせの候補はリスト）、無ければ strategy_name と source から（古い行）。
    割り当てられなければ None。"""
    f = r.get("family")
    if f:
        return f
    name, src = str(r.get("strategy_name") or ""), str(r.get("source") or "")
    if src == "research:plan" or name.startswith("_plan"):
        return "plan"
    if name in _ACCOUNT:
        return "account"
    if name in _AI:
        return "ai"
    if name in rule_names():
        return f"rule:{name}"
    return None


def _member(r: dict, fams) -> bool:
    """行がどれかの系統に入るか。組み合わせの候補の行（family がリスト）は、その全部の系統に入る。"""
    f = family_of(r)
    if f is None:
        return False
    return any(x in fams for x in (f if isinstance(f, list) else [f]))


def _norm(params) -> str:
    try:
        return json.dumps(params, sort_keys=True, ensure_ascii=False, default=_jsonable)
    except Exception:
        return str(params)


def n_family(family, cfg: dict | None = None, rows: list[dict] | None = None, con=None) -> dict:
    """系統の中の N = historical の違う設定の数 ＋ 手作業の推定（どの系統にも）＋ 台帳の違う設定の数（v_sample・NOT_COUNTED を除く）
    ＋（con があれば）cutoff より後の口座・AI の研究の試行数（research_log。違う設定かは見ずに全部足す＝保守的）。
    リストなら系統ごとの和。historical に無い系統は今までの全体の N で代える（警告）。"""
    hist = historical()
    fam = hist.get("families", {})
    distinct, manual = fam.get("distinct", {}), int(fam.get("journal_manual_each", 0))
    rows = read(cfg) if rows is None else rows
    unassigned = sum(counted(r) and family_of(r) is None for r in rows)
    if unassigned and "unassigned" not in _WARNED:
        _WARNED.add("unassigned")
        log.warning("試行台帳に系統を割り当てられない行が %d 行（全体の N・V にだけ入ります）", unassigned)
    per = {}
    for f in _families(family):
        if f not in distinct:
            g = n_trials(cfg, rows=rows, con=con)
            log.warning("系統 %s は historical_trials.json に無いので、今までの全体の N（%d）で代えます", f, g["N"])
            per[f] = dict(historical=g["historical"], journal_manual=0, ledger_distinct=g["ledger"],
                          account_after_cutoff=g["account_after_cutoff"], N=g["N"], source="fallback_global")
            continue
        keys = {(f, r.get("strategy_name"), _norm(r.get("params"))) for r in rows
                if counted(r) and r.get("source") != V_SAMPLE_SOURCE and _member(r, [f])}
        acc = 0
        names = _ACCOUNT if f == "account" else ("_model", "_features", "_specialists") if f == "ai" else ()
        if con is not None and names:
            try:
                q = ",".join("?" * len(names))
                acc = int(con.execute(f"SELECT COALESCE(SUM(trials),0) FROM research_log WHERE run_at > ? AND strategy IN ({q})",
                                      (hist["research_log_cutoff"], *names)).fetchone()[0])
            except Exception as e:
                log.warning("research_log が読めません（口座・AI の研究の数を足さずに数えます）: %s", e)
        n = int(distinct[f]) + manual + len(keys) + acc
        per[f] = dict(historical=int(distinct[f]), journal_manual=manual, ledger_distinct=len(keys),
                      account_after_cutoff=acc, N=n, source="family")
    return dict(family=_families(family), per_family=per, unassigned_rows=int(unassigned), N=sum(p["N"] for p in per.values()))
