"""自己保守（upkeep）: 時代の変化に置いていかれないための点検と修復（ジャーナル §105）。

KabuScout は外のもの（Yahoo・JPX・TDnet・PyPI のライブラリ・GitHub Actions・Python）に頼って動く。
それらは予告なく変わり、変わっても「実行は成功・中身は空」の静かな失敗になりやすい。ここではそれを毎週と失敗のたびに確かめる。

  python -m kabuscout.upkeep weekly  [--dry-run] [--no-verify]   毎週の点検一式（GitHub Actions の upkeep.yml）
  python -m kabuscout.upkeep triage --run-id N [--dry-run]        本番の実行が失敗したときの原因の分類と修復
  python -m kabuscout.upkeep canary [--json PATH]                 外部データ源の実地の確認だけ（失敗なら終了コード1）
  python -m kabuscout.upkeep deps   [--repair] [--dry-run]        ライブラリの更新の確認と、検証つきの更新の提案

やること・やらないこと:
- 外部データ源（カナリア）: 本番と同じ取得関数で少しだけ取り、列・件数・日付まで確かめる（HTTP 200 だけでは見ない）
- ライブラリ: 取得・読み取り系（yfinance など）は、新しい版で自動テストとカナリアと株価の一致が通ったときだけ更新の PR を作る。
  数値計算系（numpy・pandas・scikit-learn・joblib・pyarrow）はAIの数値と保存済みのモデルの読み込みに関わるので、知らせるだけ。
  手元の Mac（Python 3.9）で依存まで含めて入らない版は提案しない。例外は Yahoo からの取得が壊れたときで、クラウドだけ直す案を
  「Mac には入らない」と明記して出す（マージはユーザーが決める）
- GitHub Actions の部品・Python の版: 知らせるだけ（版上げで挙動が変わることがある。PR #31 の upload-pages-artifact の例）
- AI の効きの衰え: 見張りだけ（§105 で先に決めた基準）。売買の設定は変えない
- 本番の実行の失敗: 原因を分類して、1つの Issue に追記し、通知する。自動の再実行はしない
  （daily には status.json で判定する予備起動が3回あり、再実行は同じ run_id のキャッシュの保存や autotrade の注文と重なるため）
- 定時実行の60日停止: 最後のコミットからの日数を見張る（API で有効にし直すだけで止まらなくなるかは、公式の文書で確かめられなかった）
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
REPO_DEFAULT = "dakiishu-boop/kabuscout"
REPORT_TITLE = "🩺 自己保守（upkeep）の週次レポート"
FAILURE_TITLE = "🔧 自己保守（upkeep）: 本番の実行の失敗"
STATE_RE = re.compile(r"<!-- upkeep-state (\{.*?\}) -->", re.S)

# ライブラリの区分
FETCH_TIER = {"yfinance", "requests", "lxml", "openpyxl", "xlrd", "pypdf", "jpholiday", "pyyaml"}   # 取得・読み取り: 検証つきで自動の提案
NUMERIC_TIER = {"numpy", "pandas", "scikit-learn", "joblib", "pyarrow"}                             # 数値・モデル: 知らせるだけ
MIN_AGE_DAYS = 7          # 出たばかりの版は1週間待つ（壊れた版がすぐ取り下げられることがある）。--repair のときは待たない
LOCAL_PYTHON = "3.9"      # 手元の Mac の Python（requirements.txt の注記・launchd のジョブ）。config.yaml の upkeep.local_python で変えられる
STATUS_ICON = {"ok": "✅", "info": "ℹ️", "caution": "🟡", "alert": "🔴", "error": "⚠️"}
EDGE_WINDOWS = (52, 104)  # 週。§105 で先に決めた窓
EDGE_MIN_PAST = 100       # 比べる過去の窓がこれより少なければ判定しない


def item(key: str, title: str, status: str, summary: str, details: list[str] | None = None, action: str = "", **extra) -> dict:
    return dict(key=key, title=title, status=status, summary=summary, details=details or [], action=action, **extra)


# ============================================================== GitHub
class GitHub:
    """GitHub の REST API（Actions の GITHUB_TOKEN か GH_TOKEN）。dry_run では書き込みをせずに記録だけ残す。"""

    def __init__(self, repo: str | None = None, token: str | None = None, dry_run: bool = False):
        self.repo = repo or os.environ.get("GITHUB_REPOSITORY") or REPO_DEFAULT
        self.token = token if token is not None else (os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "")
        self.api = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
        self.dry_run = dry_run
        self.writes: list[dict] = []   # dry_run で「書いたはずのもの」

    def _headers(self) -> dict:
        h = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "kabuscout-upkeep"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def get(self, path: str, **params):
        r = requests.get(f"{self.api}/{path.lstrip('/')}", headers=self._headers(), params=params or None, timeout=30)
        r.raise_for_status()
        return r.json()

    def text(self, path: str) -> str:
        r = requests.get(f"{self.api}/{path.lstrip('/')}", headers=self._headers(), timeout=60)
        r.raise_for_status()
        return r.text

    def write(self, method: str, path: str, body: dict):
        if self.dry_run:
            self.writes.append(dict(method=method, path=path, body=body))
            log.info("[dry-run] %s %s %s", method, path, (body.get("title") or body.get("body", ""))[:80])
            return None
        r = requests.request(method, f"{self.api}/{path.lstrip('/')}", headers=self._headers(), json=body, timeout=30)
        r.raise_for_status()
        return r.json() if r.content else None

    def find_issue(self, title: str) -> dict | None:
        """題名が同じで、Actions（github-actions[bot]）かリポジトリの持ち主が作った、開いている Issue。
        公開リポジトリなので、誰かが同じ題名の Issue を作っても、それを読み書きしない。"""
        trusted = {"github-actions[bot]", self.repo.split("/")[0]}
        try:
            for it in self.get(f"repos/{self.repo}/issues", state="open", per_page=100):
                if it.get("title") == title and "pull_request" not in it and (it.get("user") or {}).get("login") in trusted:
                    return it
        except Exception as e:
            log.warning("Issue の一覧を読めません: %s", e)
        return None


def read_state(issue: dict | None) -> dict:
    m = STATE_RE.search((issue or {}).get("body") or "")
    try:
        return json.loads(m.group(1)) if m else {}
    except Exception:
        return {}


def with_state(body: str, state: dict) -> str:
    return body.rstrip() + f"\n\n<!-- upkeep-state {json.dumps(state, ensure_ascii=False, sort_keys=True)} -->\n"


# ============================================================== 外部データ源（カナリア）
def _last_business_day(before: date) -> date:
    """before より前の、東証が開いていたはずの最後の日（土日・祝日・年末年始を除く）。"""
    import jpholiday
    d = before - timedelta(days=1)
    while d.weekday() >= 5 or jpholiday.is_holiday(d) or (d.month == 12 and d.day == 31) or (d.month == 1 and d.day <= 3):
        d -= timedelta(days=1)
    return d


def _probe(name: str, fn) -> dict:
    t0 = time.time()
    try:
        ok, detail, extra = fn()
    except Exception as e:
        ok, detail, extra = False, f"{type(e).__name__}: {str(e)[:200]}", {}
    return dict(name=name, ok=bool(ok), detail=detail, seconds=round(time.time() - t0, 1), **extra)


def canary(cfg: dict, today: date | None = None) -> dict:
    """本番と同じ取得関数で、各データ源から少しだけ取って中身を確かめる。EDINET は米国の実行環境から遮断されているので見ない（§ 次の候補 10）。"""
    from . import alerts, data, flows, macro, tdnet
    today = today or datetime.now(timezone(timedelta(hours=9))).date()
    proxy = cfg["universe"]["market_proxy"]
    probes = []

    def jpx_universe():
        df = data.fetch_jpx_universe(cfg["universe"]["markets"])
        good = df["code"].astype(str).str.fullmatch(r"[0-9A-Z]{4}").mean() if len(df) else 0
        ok = 3000 <= len(df) <= 6000 and good >= 0.99 and df["sector33"].notna().mean() > 0.95
        return ok, f"{len(df)}銘柄（コードの形が正しい割合 {good:.1%}）", {}

    def yahoo():
        codes = ["7203", "6758", "8306", "9984", proxy]
        start = (pd.Timestamp(today) - pd.Timedelta(days=40)).strftime("%Y-%m-%d")
        out = data._download(codes, 10, start=start)
        retried = [x for x in codes if x not in out["close"].columns]
        if retried:   # 新しいマシンの最初の取得で yfinance の内部のキャッシュ（SQLite）が競合することがある（2026-12-02 の試し）。1回だけ取り直す
            time.sleep(3)
            again = data._download(retried, 10, start=start)
            if not again["close"].empty:
                out = {f: pd.concat([out[f], again[f]], axis=1) if not out[f].empty else again[f] for f in out}
        c = out["close"]
        missing = [x for x in codes if x not in c.columns]
        newest = c.index.max() if len(c) else None
        lag = (pd.Timestamp(today) - newest).days if newest is not None else 999
        need = pd.Timestamp(_last_business_day(today))
        vol_ok = "volume" in out and not out["volume"].empty and float(out["volume"].get("7203", pd.Series(dtype=float)).fillna(0).sum()) > 0
        acts = all(f in out and not out[f].empty for f in ("dividends", "splits"))
        ok = not missing and newest is not None and newest >= need and vol_ok and acts
        past = c[c.index < pd.Timestamp(today)].tail(10)   # 今日の足は場中で動くので比べない
        closes = {str(d.date()): {k: (None if pd.isna(v) else float(v)) for k, v in row.items()} for d, row in past.iterrows()}
        detail = (f"{len(c.columns)}/{len(codes)}銘柄・最新 {newest:%Y-%m-%d}（{lag}日前・必要 {need:%m/%d}）・出来高 {'あり' if vol_ok else '無し'}・"
                  f"配当/分割の列 {'あり' if acts else '無し'}" if newest is not None else "株価が1本も取れない")
        if missing:
            detail += f"・取れない: {', '.join(missing)}"
        elif retried:
            detail += f"・1回目は取れず取り直しで取れた: {', '.join(retried)}"
        return ok, detail, {"closes": closes}

    def macro_():
        import tempfile as tf
        with tf.TemporaryDirectory() as d:
            c2 = copy.deepcopy(cfg)
            c2["data"]["db_path"] = Path(d) / "x.db"
            m = macro.update(c2)
        latest = {k: (m[k].last_valid_index()) for k in macro.SYMBOLS}
        stale = [k for k, v in latest.items() if v is None or (pd.Timestamp(today) - v).days > 7]
        return (len(m) > 1000 and not stale), f"{len(m)}日分・止まっている: {', '.join(stale) or 'なし'}", {}

    def tdnet_():
        day = _last_business_day(today)
        r = requests.get(tdnet.API.format(d=day.strftime("%Y%m%d")), headers=tdnet.UA, timeout=30)
        r.raise_for_status()
        its = tdnet.items(r.json())
        keys_ok = all({"title", "pubdate", "company_code"} <= set(t) for t in its)
        dates_ok = bool(its) and pd.Timestamp(its[0]["pubdate"]).date() == day
        ok = len(its) >= 30 and keys_ok and dates_ok
        return ok, f"{day:%m/%d} の開示 {len(its)}件（項目 {'揃う' if keys_ok else '欠け'}・日付 {'一致' if dates_ok else '不一致'}）", {}

    def jpx_alerts():
        codes = alerts.fetch(pd.Timestamp(today))
        return len(codes) > 0, f"{len(codes)}銘柄（0件はページの形が変わった合図）", {}

    def jpx_flows():
        m = flows._links(flows.MARGIN_PAGE, r"_mtall\.pdf")
        lend = flows._links(flows.LENDING_PAGE, r"Premium_Charges\.xlsx")
        sh = flows._links(flows.SHORT_PAGE, r"_Short_Positions\.xlsx?")
        ok = bool(m) and bool(lend) and bool(sh)
        return ok, f"信用残のPDF {len(m)}件・品貸料 {len(lend)}件・空売り残高 {len(sh)}件の案内", {}

    for name, fn in (("JPX 銘柄一覧", jpx_universe), ("Yahoo 株価", yahoo), ("Yahoo 海外市場・為替", macro_),
                     ("TDnet 適時開示", tdnet_), ("JPX 監理・整理銘柄", jpx_alerts), ("JPX 需給（信用残・空売り・品貸料）", jpx_flows)):
        probes.append(_probe(name, fn))
        log.info("カナリア %s: %s %s", name, "OK" if probes[-1]["ok"] else "NG", probes[-1]["detail"])
    return dict(date=str(today), ok=all(p["ok"] for p in probes), probes=probes,
                yahoo_ok=next(p["ok"] for p in probes if p["name"] == "Yahoo 株価"))


def canary_item(c: dict) -> dict:
    bad = [p for p in c["probes"] if not p["ok"]]
    details = [f"{'✅' if p['ok'] else '🔴'} {p['name']}: {p['detail']}（{p['seconds']}秒）" for p in c["probes"]]
    if not bad:
        return item("canary", "外部データ源", "ok", f"{len(c['probes'])}つとも想定どおり", details)
    action = "取得元の仕様が変わった可能性。kabuscout の該当の取得関数を直す（Issue を Claude Code に渡せる）"
    if not c.get("yahoo_ok", True):
        action = "Yahoo の仕様変更なら、yfinance の新しい版で直ることが多い（この点検が新しい版を試して、通れば PR を作る）。" + action
    return item("canary", "外部データ源", "alert", f"{len(bad)}つが想定外: " + "、".join(p["name"] for p in bad), details, action)


def compare_closes(a: dict, b: dict, tol: float = 0.001) -> tuple[bool, str]:
    """2つのカナリアの株価（日付→銘柄→終値）が一致するか。ライブラリを替えても同じ値段が取れることの確認。"""
    diffs, n = [], 0
    for d, row in a.items():
        for k, v in row.items():
            w = (b.get(d) or {}).get(k)
            if v is None or w is None:
                continue
            n += 1
            diffs.append(abs(w / v - 1) if v else 0.0)
    if n == 0:
        return False, "比べられる株価が無い"
    worst = max(diffs)
    return worst <= tol, f"{n}本を比べて最大のずれ {worst:.4%}"


# ============================================================== ライブラリ
REQ_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)\s*(==|>=|~=|<=|>|<)?\s*([^\s#;]+)?")


def parse_requirements(text: str) -> list[dict]:
    out = []
    for i, line in enumerate(text.splitlines()):
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("-"):
            continue
        m = REQ_RE.match(s)
        if m:
            out.append(dict(line=i, name=m.group(1), norm=m.group(1).lower().replace("_", "-"), op=m.group(2) or "", version=m.group(3) or ""))
    return out


def _py_ok(spec: str | None, py: str) -> bool:
    if not spec:
        return True
    try:
        from packaging.specifiers import SpecifierSet
        return SpecifierSet(spec).contains(f"{py}.99", prereleases=True)
    except Exception:
        return True   # 読めない指定は止めない（pip が最後に判断する）


def pypi_info(name: str, session=None) -> dict:
    """PyPI の JSON から、版ごとの (出た日, 対応する Python) を返す（取り下げ・試験版を除く）。"""
    s = session or requests
    r = s.get(f"https://pypi.org/pypi/{name}/json", timeout=30)
    r.raise_for_status()
    js = r.json()
    rel = {}
    for v, files in js.get("releases", {}).items():
        files = [f for f in files if not f.get("yanked")]
        if not files:
            continue
        up = min(pd.Timestamp(f["upload_time_iso_8601"] if f.get("upload_time_iso_8601") else f["upload_time"]) for f in files)
        rel[v] = dict(uploaded=up.tz_localize(None) if up.tzinfo else up, requires_python=files[0].get("requires_python"))
    return dict(name=js["info"]["name"], latest=js["info"]["version"], releases=rel)


def _ver(v: str):
    from packaging.version import Version
    return Version(v)


def newest(info: dict, pythons: list[str], min_age_days: int = 0, now: pd.Timestamp | None = None) -> str | None:
    """pythons のすべてで入り、出てから min_age_days 日たった、いちばん新しい正式版。"""
    from packaging.version import InvalidVersion
    now = now if now is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    best = None
    for v, r in info["releases"].items():
        try:
            pv = _ver(v)
        except InvalidVersion:
            continue
        if pv.is_prerelease or pv.is_devrelease:
            continue
        if (now - r["uploaded"]).days < min_age_days:
            continue
        if not all(_py_ok(r["requires_python"], p) for p in pythons):
            continue
        if best is None or pv > _ver(best):
            best = v
    return best


def resolves(req_text: str, python: str) -> tuple[bool, str]:
    """requirements 一式が、その Python の版で依存まで含めて入るか（pip に解かせるだけで、入れはしない）。
    ライブラリ自身が対応する Python を書いていなくても、依存するライブラリが古い Python を切ることがある
    （yfinance 1.3.0 以降は curl_cffi>=0.14 が要り、それが Python 3.10 以上。2026-12-02 に Mac の 3.9 で確かめた）。"""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "requirements.txt"
        f.write_text(req_text)
        cmds = [[sys.executable, "-m", "pip", "install", "--dry-run", "--ignore-installed", "--only-binary=:all:",
                 "--python-version", python, "--quiet", "--disable-pip-version-check", "-r", str(f)],
                ["uv", "pip", "compile", "--quiet", "--python-version", python, str(f)]]   # pip が無い環境（uv で作った仮想環境）
        last = "pip も uv も使えない"
        for cmd in cmds:
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=scrubbed_env())
            except (FileNotFoundError, subprocess.TimeoutExpired) as e:
                last = str(e)
                continue
            out = p.stdout + p.stderr
            if p.returncode == 0:
                return True, ""
            if "No module named pip" in out:
                last = "pip が無い"
                continue
            m = re.search(r"No matching distribution found for (\S+)", out) or re.search(r"(Because .*?unsatisfiable)", out, re.S)
            why = m.group(1) if m else (out.strip().splitlines()[-1] if out.strip() else "入らない")
            return False, re.sub(r"\s+", " ", why).strip()[:240]
        return False, f"判定できない（{last}）"


MAX_RESOLVE_TRIES = 6   # 新しい版から順に、依存まで含めて入るかを試す回数（1回 数秒〜十数秒）


def deps_check(req_text: str, cloud_pythons: list[str], local_python: str, repair: bool = False,
               fetch=pypi_info, now: pd.Timestamp | None = None, resolve=resolves) -> dict:
    """固定している版（==）ごとに、更新の候補（自動で提案するもの）と、知らせるだけのものを分ける。
    候補は「対応する Python の表示」で絞ったうえで、新しい版から順に、手元の Mac とクラウドの両方で依存まで含めて入るかを pip に解かせて決める。"""
    both = sorted(set(cloud_pythons) | {local_python}, key=lambda v: (v != local_python, v))   # 厳しい手元から先に試す
    candidates, notices, errors, rows = [], [], [], []
    for r in parse_requirements(req_text):
        if r["op"] != "==":
            continue
        try:
            info = fetch(r["norm"])
        except Exception as e:
            errors.append(f"{r['name']}: PyPI を読めない（{e}）")
            continue
        cur = r["version"]
        tier = "fetch" if r["norm"] in FETCH_TIER else "numeric" if r["norm"] in NUMERIC_TIER else "other"
        overall = newest(info, [], 0, now)
        # 対応する Python の表示と、出てからの日数で絞った版（新しい順）
        ok_meta = sorted((v for v in info["releases"]
                          if newest(dict(releases={v: info["releases"][v]}), both, 0 if repair else MIN_AGE_DAYS, now) == v
                          and _ver(v) > _ver(cur)), key=_ver, reverse=True)
        target, blocked = None, []
        if tier == "fetch":
            for v in ok_meta[:MAX_RESOLVE_TRIES]:
                trial = apply_candidates(req_text, [dict(name=r["name"], line=r["line"], frm=cur, to=v)])
                bad = next(((py, why) for py in both for ok, why in [resolve(trial, py)] if not ok), None)
                if bad is None:
                    target = v
                    break
                blocked.append((v, *bad))
        else:
            target = ok_meta[0] if ok_meta else None
        cloud_only = False
        if tier == "fetch" and target is None and repair:
            # 取得が壊れているときだけ: 手元の Mac では入らなくても、クラウドで入る版で直す案を出す（マージするかはユーザーが決める）。
            # 候補は「クラウドの Python だけ」で絞り直す（Mac の版を切ったと表示している版も含めるため）
            cloud_meta = sorted((v for v in info["releases"]
                                 if newest(dict(releases={v: info["releases"][v]}), cloud_pythons, 0, now) == v and _ver(v) > _ver(cur)),
                                key=_ver, reverse=True)
            for v in cloud_meta[:MAX_RESOLVE_TRIES]:
                trial = apply_candidates(req_text, [dict(name=r["name"], line=r["line"], frm=cur, to=v)])
                if all(resolve(trial, py)[0] for py in cloud_pythons):
                    target, cloud_only = v, True
                    break
        rows.append(dict(name=r["name"], current=cur, target=target or cur, latest=overall, tier=tier))
        if target and tier == "fetch":
            candidates.append(dict(name=r["name"], line=r["line"], frm=cur, to=target, cloud_only=cloud_only))
        elif target:
            notices.append(f"{r['name']} {cur} → {target}（数値・モデルに関わるので自動では上げない。上げるならユーザーの判断で、AIの再学習と過去の検証の比較をしてから）")
        if blocked:
            v, py, why = blocked[0]
            where = f"手元の Mac の Python {py}" if py == local_python else f"クラウドの Python {py}"
            more = f"（{blocked[-1][0]}〜{v} の{len(blocked)}版を試した）" if len(blocked) > 1 else ""
            notices.append(f"{r['name']} {v} は、依存まで含めると{where} では入らない: {why}{more}")
        if overall and _ver(overall) > _ver(target or cur) and not (blocked and blocked[0][0] == overall):
            rp = info["releases"][overall]["requires_python"]
            if not all(_py_ok(rp, p) for p in cloud_pythons):
                why = f"クラウドの Python {'/'.join(cloud_pythons)} でも入らない（{rp}）"
            elif not _py_ok(rp, local_python):
                why = f"手元の Mac の Python {local_python} では入らない（{rp}）"
            elif (now if now is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)) - info["releases"][overall]["uploaded"] < pd.Timedelta(days=MIN_AGE_DAYS) and not repair:
                why = f"出てから{MIN_AGE_DAYS}日たっていないので、来週以降に試す"
            else:
                why = "試した版の範囲より新しいか、上の理由で入らない"
            notices.append(f"{r['name']} の最新 {overall} は{why}")
    return dict(candidates=candidates, notices=notices, errors=errors, rows=rows, pythons=both, repair=repair)


def apply_candidates(req_text: str, candidates: list[dict]) -> str:
    lines = req_text.splitlines()
    for c in candidates:
        lines[c["line"]] = re.sub(rf"(^\s*{re.escape(c['name'])}\s*==\s*){re.escape(c['frm'])}", rf"\g<1>{c['to']}", lines[c["line"]])
    return "\n".join(lines) + ("\n" if req_text.endswith("\n") else "")


def deps_item(d: dict) -> dict:
    details = [f"{r['name']}: {r['current']}（区分 {r['tier']}・手元とクラウドの両方で入る最新 {r['target']}・PyPI の最新 {r['latest']}）" for r in d["rows"]]
    details += d["notices"] + d["errors"]
    if d["candidates"]:
        s = "、".join(f"{c['name']} {c['frm']} → {c['to']}" for c in d["candidates"])
        return item("deps", "ライブラリ", "caution", f"更新の候補: {s}", details, "検証が通れば PR を作る。中身を見てマージする", candidates=d["candidates"])
    if d["errors"]:
        return item("deps", "ライブラリ", "error", "PyPI を読めないものがある", details)
    if d["notices"]:
        return item("deps", "ライブラリ", "info", f"自動では上げないもの {len(d['notices'])}件", details,
                    "数値計算系の更新と Python の版上げは、まとめてユーザーと相談する")
    return item("deps", "ライブラリ", "ok", "固定している版はどれも最新", details)


SECRET_ENV = ("GH_TOKEN", "GITHUB_TOKEN", "DISCORD_WEBHOOK_URL", "NTFY_TOPIC", "EDINET_API_KEY", "JQUANTS_API_KEY",
              "ANTHROPIC_API_KEY", "ACTIONS_RUNTIME_TOKEN", "ACTIONS_ID_TOKEN_REQUEST_TOKEN")


def scrubbed_env() -> dict:
    """新しい版のライブラリを試す子プロセスには、鍵・トークンを渡さない（出たばかりの版を入れることもあるため）。"""
    return {k: v for k, v in os.environ.items() if k not in SECRET_ENV}


def canary_regressions(base: dict | None, new: dict | None) -> list[str]:
    """新しい版のカナリアで、今の版では取れていたのに取れなくなったデータ源（今の版でも取れないものは数えない）。
    Yahoo は今の版で取れなくても、新しい版では取れることを求める（それが修復の目的）。"""
    if not new:
        return ["カナリアの結果が無い"]
    before = {p["name"]: p["ok"] for p in (base or {}).get("probes", [])}
    out = []
    for p in new["probes"]:
        if not p["ok"] and (before.get(p["name"], True) or p["name"] == "Yahoo 株価"):
            out.append(f"{p['name']}: {p['detail']}")
    return out


def build_lock(req_path: Path, root: Path = ROOT, free: tuple[str, ...] = (), make=None) -> dict:
    """新しい requirements.txt から requirements.lock の中身を作る（§159）。上げる名前（free）のほかは今の lock の版にそろえる。
    クラウドと同じ Linux・Python 3.11 でなければ作らない（本番では入らない wheel を指してしまうため）。"""
    from . import lockfile
    lockfile.check_cloud()
    cur = root / "requirements.lock"
    return (make or lockfile.make)(req_path, "requirements.lock", keep=cur.read_text() if cur.exists() else "", free=free, env=scrubbed_env())


def verify_requirements(req_text: str, root: Path = ROOT, python: str | None = None, timeout: int = 2400,
                        base_canary: dict | None = None, free: tuple[str, ...] = ()) -> dict:
    """新しい requirements で lock を作り直し（§159）、その lock から使い捨ての仮想環境に入れて、自動テスト（ネット無し）とカナリア（実地）を通す。
    本番は lock から入れる（§147）ので、確かめるのも lock の版の組み合わせにする。
    カナリアは「今の版より悪くならない」ことを見る（JPX の一時的な停止など、ライブラリと関係ない失敗で更新を止めないため）。"""
    tmp = Path(tempfile.mkdtemp(prefix="upkeep-"))
    py = tmp / "venv" / "bin" / "python"
    (tmp / "requirements.txt").write_text(req_text)
    steps = []
    lock = None
    drift = []

    def make_lock():
        nonlocal lock, drift
        from .lockfile import HashDrift
        try:
            lock = build_lock(tmp / "requirements.txt", root, free)
        except HashDrift as e:   # §159: 差し替えのおそれ。ただの検証の失敗と分けて返す
            drift = e.drift
            steps.append(dict(name="🚨 lock の作り直し（ハッシュが今の lock と違う）", ok=False, tail=str(e)[-3000:]))
            log.warning("検証 lock の作り直し: ハッシュが今の lock と違う")
            return False
        except Exception as e:
            steps.append(dict(name="lock の作り直し", ok=False, tail=str(e)[-1500:]))
            log.info("検証 lock の作り直し: NG")
            return False
        (tmp / "requirements.lock").write_text(lock["text"])
        steps.append(dict(name="lock の作り直し" + ("（今の lock の版にそろえると解けないので、依存もそろえずに解いた）" if lock["loose"] else ""),
                          ok=True, tail="\n".join(lock["changes"])))
        log.info("検証 lock の作り直し: OK（%s）", "、".join(lock["changes"]) or "違いなし")
        return True

    def run(name, cmd, cwd=None):
        try:
            p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=scrubbed_env())
            ok, out = p.returncode == 0, (p.stdout + p.stderr)
        except subprocess.TimeoutExpired as e:
            ok, out = False, f"時間切れ: {e}"
        steps.append(dict(name=name, ok=ok, tail="\n".join(out.strip().splitlines()[-25:])))
        log.info("検証 %s: %s", name, "OK" if ok else "NG")
        return ok

    ok = (make_lock()
          and run("仮想環境", [python or sys.executable, "-m", "venv", str(tmp / "venv")])
          and run("インストール（lock から・ハッシュを確かめる）", [str(py), "-m", "pip", "install", "-q", "--require-hashes",
                                                       "-r", str(tmp / "requirements.lock"), "-r", str(root / "requirements-dev.lock")])
          and run("自動テスト（pytest）", [str(py), "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=root))
    canary_js = None
    if ok:
        run("カナリアの実行", [str(py), "-m", "kabuscout.upkeep", "canary", "--json", str(tmp / "canary.json")], cwd=root)
        steps.pop()   # 終了コードではなく、下で「今の版より悪くならないか」で判定する
        canary_js = json.loads((tmp / "canary.json").read_text()) if (tmp / "canary.json").exists() else None
        reg = canary_regressions(base_canary, canary_js)
        steps.append(dict(name="カナリア（実地の取得・今の版より悪くならない）", ok=not reg, tail="\n".join(reg)))
        ok = not reg
    return dict(ok=bool(ok), steps=steps, canary=canary_js, lock=lock, hash_drift=drift)


def propose_update(gh: GitHub, root: Path, req_new: str, candidates: list[dict], verification: dict, compare: str, base: str = "main") -> dict:
    """検証済みの更新をブランチに載せて PR を作る。Actions に PR を作る権限が無ければ、ブランチの比較ページを返す。"""
    branch = "upkeep/deps-" + "-".join(f"{c['name']}-{c['to']}" for c in candidates)
    title = "自己保守: " + "、".join(f"{c['name']} {c['frm']} → {c['to']}" for c in candidates) + \
        ("（取得の修復・手元の Mac には入らない版）" if any(c.get("cloud_only") for c in candidates) else "")
    lock = verification.get("lock")
    if not lock:   # 本番は lock から入れる（§147）ので、lock の無い提案は本番に効かない
        raise RuntimeError("検証の結果に lock が無いので、提案を作らない（§159）")
    steps = "\n".join(f"- {'✅' if s['ok'] else '🔴'} {s['name']}" for s in verification["steps"])
    lock_md = ("\n**requirements.lock も作り直した**（§147・§159。クラウドの本番はこちらから入る）。lock で変わった版:\n"
               + ("".join(f"- {c}\n" for c in lock["changes"]) or "- なし\n")
               + ("- ⚠️ 今の lock の版にそろえると解けなかったので、依存もそろえずに解いた。上の一覧に、頼んでいない依存の版上げが入っている\n"
                  if lock.get("loose") else "") + "\n")
    body = ("自己保守（`python -m kabuscout.upkeep`、ジャーナル §105）が作った更新の提案です。\n\n"
            "| ライブラリ | 今 | 新しい版 |\n|---|---|---|\n" + "".join(f"| {c['name']} | {c['frm']} | {c['to']} |\n" for c in candidates) +
            f"\n新しい版で確かめたこと（使い捨ての仮想環境・Python {sys.version_info.major}.{sys.version_info.minor}）:\n{steps}\n"
            f"- 株価の一致（今の版と新しい版で同じ日の終値）: {compare}\n" + lock_md
            + ("\n⚠️ **この版は手元の Mac（Python " + LOCAL_PYTHON + "）には入らない**（依存するライブラリが新しい Python を要る）。"
               "取得（またはライブラリのインストール）が壊れたので、クラウドを直すための案として出している。マージすると、Mac で requirements.txt を入れ直したときに失敗する。"
               "Mac の今の仮想環境は、入れ直さない限り古い版のまま（launchd のジョブは requirements.txt を入れ直さない）なので、Mac 側の取得は直らない。"
               "Mac の Python を上げるまで待つか、ユーザーが決める。\n\n"
               if any(c.get("cloud_only") for c in candidates) else
               f"手元の Mac（Python {LOCAL_PYTHON}）とクラウドの両方で、依存まで含めて入ることを pip で確かめた（入れて動かしてはいない）。\n") +
            "この PR は Actions が作ったので、PR のテスト（tests.yml）は自動では動きません（GitHub の仕様）。上の pytest が同じものです。\n\n"
            "売買の判断は変えていません（取得・読み取り系のライブラリだけ）。\n\n🤖 kabuscout upkeep")
    out = dict(branch=branch, title=title, url=None, compare=f"https://github.com/{gh.repo}/compare/{base}...{branch}")
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True)
    try:
        if git("ls-remote", "--heads", "origin", branch).stdout.strip():
            out["note"] = "同じ提案のブランチがもうある（前の週に提案済み）"
            return out
    except Exception as e:
        log.warning("ブランチの有無を確かめられません: %s", e)
    if gh.dry_run:
        gh.writes.append(dict(method="PR", path=branch, body=dict(title=title, body=body)))
        out["note"] = "dry-run: ブランチと PR は作っていない"
        return out
    orig = git("rev-parse", "HEAD").stdout.strip()
    try:
        git("checkout", "-B", branch)
        (root / "requirements.txt").write_text(req_new)
        (root / "requirements.lock").write_text(lock["text"])
        git("add", "requirements.txt", "requirements.lock")
        git("-c", "user.name=github-actions[bot]", "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com",
            "commit", "-m", title + "\n\n自己保守（kabuscout.upkeep）の検証つきの提案。requirements.lock も作り直した。ジャーナル §105・§159")
        dest = f"https://x-access-token:{gh.token}@github.com/{gh.repo}.git" if gh.token else "origin"
        try:
            git("push", dest, f"HEAD:refs/heads/{branch}")
        except subprocess.CalledProcessError as e:   # 鍵を記録に残さない
            raise RuntimeError(f"ブランチを push できない: {(e.stderr or '').replace(gh.token or '@@', '***')[-300:]}") from None
        out["created"] = True
    finally:
        git("checkout", "--force", orig)   # 残りの点検は元のコードで続ける
    try:
        pr = gh.write("POST", f"repos/{gh.repo}/pulls", dict(title=title, head=branch, base=base, body=body))
        out["url"] = (pr or {}).get("html_url")
    except requests.HTTPError as e:
        out["note"] = (f"PR を作れなかった（{e.response.status_code if e.response is not None else ''}）。"
                       f"リポジトリの設定 Settings → Actions → General の「Allow GitHub Actions to create and approve pull requests」が"
                       f"オフだと作れない。比較ページから手で PR を作れる")
    return out


# ============================================================== GitHub Actions の部品・Python の版
USES_RE = re.compile(r"uses:\s*([\w.\-]+/[\w.\-]+)(?:/[\w./\-]+)?@v?(\d+)")


def workflow_uses(root: Path = ROOT) -> dict:
    """{owner/repo: {major, files}}（同じ部品で版がばらばらなら一番古いもの）。"""
    out = {}
    for p in sorted((root / ".github" / "workflows").glob("*.y*ml")):
        for repo, major in USES_RE.findall(p.read_text()):
            e = out.setdefault(repo, dict(major=int(major), files=set()))
            e["major"] = min(e["major"], int(major))
            e["files"].add(p.name)
    return out


def workflow_pythons(root: Path = ROOT) -> list[str]:
    vs = set()
    for p in (root / ".github" / "workflows").glob("*.y*ml"):
        vs |= set(re.findall(r"python-version:\s*[\"']?(\d+\.\d+)", p.read_text()))
    return sorted(vs) or ["3.11"]


def actions_item(gh: GitHub, root: Path = ROOT) -> dict:
    uses = workflow_uses(root)
    behind, errors = [], []
    for repo, e in sorted(uses.items()):
        try:
            tag = gh.get(f"repos/{repo}/releases/latest")["tag_name"]
            m = re.match(r"v?(\d+)", tag)
            if m and int(m.group(1)) > e["major"]:
                behind.append(f"{repo}: v{e['major']} → 最新 {tag}（{', '.join(sorted(e['files']))}）")
        except Exception as ex:
            errors.append(f"{repo}: 最新の版を読めない（{str(ex)[:80]}）")
    if behind:
        return item("actions", "GitHub Actions の部品", "info", f"新しい大きな版がある部品 {len(behind)}つ", behind + errors,
                    "版上げは挙動が変わることがある（PR #31 の upload-pages-artifact・checkout の例）。変わる点を読んでから上げる。"
                    "古い版が止められる前に GitHub が警告を出すので、実行の警告（Annotations）も見る")
    if errors and len(errors) == len(uses):
        return item("actions", "GitHub Actions の部品", "error", "最新の版を読めない", errors)
    return item("actions", "GitHub Actions の部品", "ok", "どれも最新の大きな版", errors)


def python_eol(cycle: str) -> tuple[date, str]:
    """Python の版のサポート期限。endoflife.date が読めなければ PEP 602（毎年10月に出て5年）からの目安。"""
    try:
        r = requests.get(f"https://endoflife.date/api/python/{cycle}.json", timeout=20)
        r.raise_for_status()
        return date.fromisoformat(str(r.json()["eol"])), "endoflife.date"
    except Exception:
        minor = int(cycle.split(".")[1])
        return date(2016 + minor, 10, 31), "PEP 602 からの目安"


def runtime_item(cloud: list[str], local: str, today: date | None = None, eol=None) -> dict:
    today = today or date.today()
    eol = eol or python_eol
    details, worst = [], "ok"
    rank = {"ok": 0, "info": 1, "caution": 2, "alert": 3}
    for where, v in [("クラウド（GitHub Actions）", x) for x in cloud] + [("手元の Mac", local)]:
        end, src = eol(v)
        left = (end - today).days
        if left < 0:
            st = "alert" if where.startswith("クラウド") else "caution"
            details.append(f"{STATUS_ICON[st]} {where} の Python {v}: サポート期限 {end}（{src}）を {-left}日過ぎた")
        elif left < 365:
            st = "caution"
            details.append(f"🟡 {where} の Python {v}: サポート期限 {end}（{src}）まで {left}日")
        else:
            st = "ok"
            details.append(f"✅ {where} の Python {v}: サポート期限 {end}（{src}）")
        worst = st if rank[st] > rank[worst] else worst
    action = ("期限を過ぎた Python ではセキュリティの修正が出ず、新しいライブラリも入らなくなる（numpy・pandas・scikit-learn が今の版で止まっている理由）。"
              "版を上げるときは、手元とクラウドを同時に上げ、AIの再学習と過去の検証の比較をする") if worst != "ok" else ""
    return item("runtime", "Python の版", worst, "どれもサポート期間内" if worst == "ok" else "サポート期限が近い・過ぎた版がある", details, action)


# ============================================================== AI の効きの衰え（§105 で先に決めた基準）
EDGE_SEEDS = 7  # §137: 7本（種42〜48、stop_seeds.json）の中央値で判定する。そろわない週は1本（backtest.json）に戻る
_RANK = {"ok": 0, "caution": 1, "alert": 2}


def _edge_status(pct: float) -> str:
    return "alert" if pct < 0.025 else "caution" if pct < 0.10 else "ok"


def _edge_windows(ai_curve: list, rnd_curve: list, idx_curve: list | None = None) -> list[dict]:
    """週ごとの AI とランダムの資産から、EDGE_WINDOWS の窓ごとに「AI − ランダム」（対数の差）と過去の窓の中の位置を出す（§105 の式）。"""
    def series(c):
        s = pd.Series({pd.Timestamp(d): float(v) for d, v in c}).sort_index()
        return np.log(s.where(s > 0))

    ai, rnd = series(ai_curve), series(rnd_curve)
    idx = series(idx_curve) if idx_curve else None
    rows = []
    for w in EDGE_WINDOWS:
        d = ((ai - ai.shift(w)) - (rnd - rnd.shift(w))).dropna()
        if len(d) < w + EDGE_MIN_PAST:
            rows.append(dict(weeks=w, status="ok", note="過去の窓が足りない"))
            continue
        latest = float(d.iloc[-1])
        start = d.index[-1] - pd.Timedelta(weeks=w)
        past = d[d.index <= start]
        pct = float((past < latest).mean())
        r = dict(weeks=w, status=_edge_status(pct), latest=latest, percentile=pct, n_past=int(len(past)), median=float(past.median()))
        if idx is not None:
            di = ((ai - ai.shift(w)) - (idx - idx.shift(w))).dropna()
            r["vs_index"] = float(di.iloc[-1]) if len(di) else None
        rows.append(r)
    return rows


def edge_seeds_usable(bt: dict, seeds: dict | None, pool_version: int | None = None) -> tuple[bool, str]:
    """7本の判定に使えるか（§137）。使えなければ、その理由（週次レポートに書き添える）"""
    if pool_version is None:
        from .pool import POOL_VERSION as pool_version
    if not seeds:
        return False, "種7本のファイル（stop_seeds.json）が無い"
    curves, rnd = seeds.get("curves") or {}, seeds.get("random")
    if not curves or not rnd:
        return False, "種7本のファイルに資産の曲線が無い（曲線を保存する前の版）"
    if seeds.get("pool_version") != pool_version:
        return False, f"種7本のシグナル表の版（{seeds.get('pool_version')}）が今の版（{pool_version}）と違う"
    if seeds.get("end") != bt.get("end"):
        return False, f"種7本の終わりの日（{seeds.get('end')}）が backtest.json（{bt.get('end')}）と違う"
    if len(curves) < EDGE_SEEDS:
        return False, f"種が {len(curves)}本しかない（{EDGE_SEEDS}本が要る）"
    return True, ""


def seeds_job_failure(gh) -> str | None:
    """日曜の研究の最後の「種7本」のジョブ（research.yml の seeds）が直近で失敗・時間切れ・取り消しなら、その一言（§137）。読めなければ None"""
    try:
        runs = gh.get(f"repos/{gh.repo}/actions/workflows/research.yml/runs", per_page=10).get("workflow_runs") or []
        for r in runs:
            jobs = gh.get(f"repos/{gh.repo}/actions/runs/{r['id']}/jobs").get("jobs") or []
            j = next((j for j in jobs if j.get("name") == "seeds"), None)
            if j is None or j.get("status") != "completed":
                continue
            if j.get("conclusion") in ("failure", "cancelled", "timed_out"):
                return f"種7本の計算が失敗（run {r['id']}、{j.get('conclusion')}）"
            return None
    except Exception as e:
        log.warning("種7本のジョブの状態を読めません: %s", e)
    return None


def edge_report(bt: dict | None, seeds: dict | None = None, seeds_failed: str | None = None, pool_version: int | None = None) -> dict:
    """AI の効き（選ぶ力）。§137: 種7本（stop_seeds.json）の「下から何%か」の中央値で 🔴/🟡 を決める。
    7本が使えない週（ファイルが無い・版や終わりの日がずれた・計算が失敗した）は、今までの1本（backtest.json）の判定に戻り、理由を書き添える。"""
    if not bt or not (bt.get("curve") or {}).get("ai") or not bt["curve"].get("random"):
        return item("edge", "AI の効き（選ぶ力）", "info", "過去ペーパートレード（backtest.json）が無いので判定しない")
    idx_curve = bt["curve"].get("index")
    ok, why = edge_seeds_usable(bt, seeds, pool_version)
    if not ok and seeds_failed:  # 7本のファイルが今週の backtest.json に追いついていない理由が「計算の失敗」と分かるとき
        why = f"{seeds_failed}（{why}）"
    one = _edge_windows(bt["curve"]["ai"], bt["curve"]["random"], idx_curve)
    details = []
    if ok:
        per = {str(s): _edge_windows(c, seeds["random"]) for s, c in sorted(seeds["curves"].items(), key=lambda kv: int(kv[0]))}
        rows, worst = [], "ok"
        for i, w in enumerate(EDGE_WINDOWS):
            got = [(s, r[i]) for s, r in per.items() if "latest" in r[i]]
            if len(got) < EDGE_SEEDS:
                rows.append(dict(weeks=w, status="ok", note="過去の窓が足りない"))
                details.append(f"{w}週: 過去の窓が足りない")
                continue
            pct = float(np.median([r["percentile"] for _, r in got]))
            lat = float(np.median([r["latest"] for _, r in got]))
            st = _edge_status(pct)
            row = dict(weeks=w, status=st, percentile=pct, latest=lat, n_past=got[0][1]["n_past"], seeds=len(got),
                       per_seed={s: dict(latest=r["latest"], percentile=r["percentile"]) for s, r in got},
                       one_seed=dict(latest=one[i].get("latest"), percentile=one[i].get("percentile")))
            if idx_curve and "vs_index" in one[i]:
                row["vs_index"] = one[i]["vs_index"]
            rows.append(row)
            worst = st if _RANK[st] > _RANK[worst] else worst
            each = "・".join(f"種{s} {math.expm1(r['latest']):+.1%}（{r['percentile']:.0%}）" for s, r in got)
            details.append(f"{STATUS_ICON[st]} {w}週: 種{len(got)}本の中央値 AI − ランダム {math.expm1(lat):+.1%}・下から {pct:.0%}"
                           f"（過去の同じ長さの窓 {row['n_past']}個）。各種: {each}")
        chk = seeds.get("check") or {}
        if chk:
            details.append(("✅ 種42 は backtest.json と一致" if chk.get("match") else
                            f"⚠️ 種42 が backtest.json と一致しない（週の資産の差の最大 {chk.get('max_rel_diff', float('nan')):.2%}）。判定は7本の中央値のまま"))
        details.append(f"材料: 種42〜48 の週ごとの過去ペーパートレード {bt.get('start')}〜{bt.get('end')}（stop_seeds.json、ランダムは1回）。"
                       f"🔴/🟡 は7本の中央値だけで決める（1本だけの値では決めない）")
        basis = "seeds"
    else:
        rows, worst = one, "ok"
        for r in rows:
            if "latest" in r:
                worst = r["status"] if _RANK[r["status"]] > _RANK[worst] else worst
        for r in rows:
            if "latest" not in r:
                details.append(f"{r['weeks']}週: {r['note']}")
                continue
            details.append(f"{STATUS_ICON[r['status']]} {r['weeks']}週: AI − ランダム {math.expm1(r['latest']):+.1%}（過去の同じ長さの窓 {r['n_past']}個の中で下から {r['percentile']:.0%}、"
                           f"中央値 {math.expm1(r['median']):+.1%}）" + (f"・参考 AI − 日経平均 {math.expm1(r['vs_index']):+.1%}" if r.get("vs_index") is not None else ""))
        details.append(f"材料: 週ごとの過去ペーパートレード {bt.get('start')}〜{bt.get('end')}（毎週の研究で種が引き直されるので値は動く）")
        details.append(f"⚠️ 種7本ではなく1本（種42）の判定に戻した: {why}")
        basis = "one"
    summary = {"ok": "過去の分布の中で普通の範囲", "caution": "下位10%より悪い窓がある", "alert": "下位2.5%より悪い窓がある"}[worst]
    summary += "（種7本の中央値）" if basis == "seeds" else "（1本の判定）"
    action = {"ok": "", "caution": "1回では何もしない。🟡 が4週続いたらユーザーと見直す（§105）",
              "alert": "選ぶ力が過去に例の少ないほど落ちている。ユーザーと見直す（売買の設定は自動では変えない）"}[worst]
    return item("edge", "AI の効き（選ぶ力）", worst, summary, details, action, windows=rows, end=bt.get("end"), basis=basis,
                fallback=None if basis == "seeds" else why)


# ============================================================== 定時実行の停止の見張り
def keepalive_item(days: float | None) -> dict:
    if days is None:
        return item("keepalive", "定時実行の60日停止", "error", "最後のコミットの日時を読めない")
    st = "alert" if days >= 55 else "caution" if days >= 45 else "ok"
    return item("keepalive", "定時実行の60日停止", st, f"main への最後のコミットから {days:.0f}日",
                [] if st == "ok" else ["公開リポジトリは60日コミットが無いと GitHub が定時実行を止める（止まって7日でキャッシュも消える）"],
                "" if st == "ok" else "何か1つ commit して main に push する（remind-push の Discord 通知と同じ）")


# ============================================================== 本番の実行の失敗の分類
TRIAGE_RULES = [
    # (区分, 説明, 修復の手順, 失敗した手順の名前の正規表現, ログの正規表現, 自動の修復（ライブラリの更新を試す）)
    # lock（§147）から入れるときのハッシュの不一致・固定の漏れは、新しい版を試しても直らない（試すと別のファイルを入れにいく）ので、
    # 「インストールの失敗」より先に見て、止めて知らせるだけにする（§159）
    ("hash", "ライブラリのファイルが lock のハッシュと合わない",
     "🚨 自動では直さない（新しい版も試さない）。PyPI の同じ版のファイルが差し替えられたか、途中で書き換えられたおそれがある。"
     "ログの「Expected / Got」とライブラリ名を見て、PyPI のその版の様子を人が確かめるまで、lock を作り直さない・再実行しない",
     r"", r"DO NOT MATCH THE HASHES", False),
    ("lock", "lock に固定されていない依存がある",
     "lock の作り忘れ・作り方の誤り。新しい版は試さない。docs/RESTORE.md「ライブラリの版（lock）」の手順で lock を作り直す PR を人が出す",
     r"", r"In --require-hashes mode, all requirements must have their versions pinned|Hashes are required in --require-hashes mode", False),
    ("backup", "バックアップ（private リポジトリへの控え）の失敗", "データはキャッシュに保存済み。BACKUP_DEPLOY_KEY とバックアップ用リポジトリを確かめる（docs/RESTORE.md）",
     r"Back up|backup", r"", False),
    ("cache", "データのキャッシュが無い", "キャッシュが消えた。restore_from_backup=true で手動実行してバックアップから戻す（docs/RESTORE.md）",
     r"cache", r"fail-on-cache-miss|Failed to restore cache entry", False),
    # 時間切れは、ログの最後に何が出ていても時間切れ（yfinance の行が残っていても修復を試さない）
    ("timeout", "時間切れ", "処理が延びた。timeout-minutes とデータの量を確かめる",
     r"", r"exceeded the maximum execution time|has timed out|The operation was canceled", False),
    ("install", "ライブラリのインストールの失敗", "PyPI 側の変更・版の取り下げの可能性。自己保守がライブラリの更新を試す",
     r"pip install|Install|Set up Python", r"No matching distribution|ResolutionImpossible|Could not find a version|error: subprocess-exited-with-error", True),
    ("yahoo", "Yahoo（yfinance）からの取得の失敗", "Yahoo の仕様変更なら yfinance の新しい版で直ることが多い。自己保守が新しい版を試し、通れば PR を作る",
     r"", r"YFRateLimitError|YFException|yfinance|finance\.yahoo|possibly delisted|No price data|No timezone found|Too Many Requests", True),
    ("source", "JPX・TDnet からの取得の失敗", "取得元のページ・API の形が変わった可能性。該当の取得関数（data.py・alerts.py・flows.py・tdnet.py）を直す",
     r"", r"jpx\.co\.jp|yanoshin|JPXの銘柄一覧ファイルが見つかりません", False),
    ("network", "一時的な通信の失敗", "多くは一時的。daily は予備の起動（18:23・20:43・翌8:17 JST）が status.json を見て自動で取り直す。それ以外は手動で再実行する",
     r"", r"ConnectionError|ReadTimeout|ConnectTimeout|Temporary failure in name resolution|RemoteDisconnected|Connection reset|50[234] Server Error|Max retries exceeded", False),
    ("code", "プログラムのエラー", "コードの不具合の可能性。この Issue（ログの末尾つき）を Claude Code に渡して直す",
     r"", r"Traceback \(most recent call last\)|Error:|Exception", False),
]
TIMEOUT_RE = re.compile(r"exceeded the maximum execution time|has timed out")
TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z ?")


def classify_failure(failed_steps: list[str], log_tail: str) -> dict:
    """失敗した手順の名前か、ログのどちらかが当てはまる最初の区分（TRIAGE_RULES の順）。"""
    steps = " / ".join(failed_steps)
    for kind, title, action, step_re, log_re, repair in TRIAGE_RULES:
        if (step_re and re.search(step_re, steps, re.I)) or (log_re and re.search(log_re, log_tail)):
            return dict(kind=kind, title=title, action=action, repair=repair)
    return dict(kind="unknown", title="原因の分からない失敗", action="ログを見て判断する。この Issue を Claude Code に渡せる", repair=False)


def error_excerpt(text: str, n: int = 60) -> str:
    """ジョブのログから、最初のエラー（##[error]）が出た手順の部分（その手順の「##[group]Run」からエラーまで）の末尾 n 行。
    前の手順の出力（キャッシュの復元の「Cache not found」など）で分類を誤らないように、手順の外は入れない（2026-11-26 の autotrade-lab の誤分類）。"""
    lines = [TS_RE.sub("", x) for x in text.splitlines() if x.strip()]
    i = next((k for k, x in enumerate(lines) if "##[error]" in x), None)
    if i is None:
        return "\n".join(lines[-n:])
    j = max((k for k in range(i) if lines[k].startswith("##[group]Run ")), default=max(0, i - n))
    return "\n".join(lines[max(j, i - n):i + 1])


def triage(gh: GitHub, run_id: int, tail_lines: int = 60) -> dict:
    run = gh.get(f"repos/{gh.repo}/actions/runs/{run_id}")
    jobs = gh.get(f"repos/{gh.repo}/actions/runs/{run_id}/jobs", per_page=100).get("jobs", [])
    steps, tails, failed = [], [], []
    for j in jobs:
        if j.get("conclusion") not in ("failure", "timed_out", "cancelled") or not j.get("steps"):
            continue
        try:
            text = gh.text(f"repos/{gh.repo}/actions/jobs/{j['id']}/logs")
        except Exception as e:
            text = f"（ログを読めない: {e}）"
        if j.get("conclusion") == "cancelled" and not TIMEOUT_RE.search(text):
            continue   # 手動の取り消し・待ち行列での取り消しは失敗として扱わない
        failed.append(j)
        steps += [f"{j['name']}: {s['name']}" for s in j.get("steps", []) if s.get("conclusion") in ("failure", "timed_out", "cancelled")]
        tails.append(f"--- {j['name']} ---\n" + (error_excerpt(text, tail_lines) if j.get("conclusion") != "cancelled" else
                                                   "\n".join(TS_RE.sub("", x) for x in text.splitlines()[-tail_lines:])))
    tail = "\n".join(tails)
    if not failed:
        return dict(run_id=run_id, name=run.get("name"), url=run.get("html_url"), conclusion=run.get("conclusion"), kind="none",
                    title="失敗ではない（手動・待ち行列での取り消し）", action="", repair=False, failed_steps=[], tail="")
    c = classify_failure(steps, tail)
    return dict(run_id=run_id, name=run.get("name"), url=run.get("html_url"), event=run.get("event"), branch=run.get("head_branch"),
                attempt=run.get("run_attempt"), created=run.get("created_at"), conclusion=run.get("conclusion"),
                failed_steps=steps, tail=tail, **c)


def triage_markdown(t: dict) -> str:
    tail = t["tail"][-6000:].replace("```", "ʼʼʼ")
    return (f"### {t['name']} の失敗（{t['created']}、[実行 {t['run_id']}]({t['url']})）\n\n"
            f"- 分類: **{t['title']}**（{t['kind']}）\n- 失敗した手順: {', '.join(t['failed_steps']) or '不明'}\n"
            f"- 修復の手順: {t['action']}\n\n<details><summary>ログの末尾</summary>\n\n```\n{tail}\n```\n</details>\n")


# ============================================================== まとめ
def render(items: list[dict], extra: str = "") -> str:
    now = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M JST")
    out = [f"# {REPORT_TITLE}", "", f"更新: {now}（`python -m kabuscout.upkeep weekly`、ジャーナル §105）", "",
           "| 点検 | 状態 | 要点 |", "|---|---|---|"]
    out += [f"| {i['title']} | {STATUS_ICON.get(i['status'], '')} | {i['summary']} |" for i in items]
    for i in items:
        out += ["", f"## {STATUS_ICON.get(i['status'], '')} {i['title']}", "", i["summary"]]
        out += [f"- {d}" for d in i["details"]]
        if i.get("action"):
            out += ["", f"**すること**: {i['action']}"]
    if extra:
        out += ["", extra]
    out += ["", "売買の判断（候補・AI・ペーパートレード・autotrade）は、この点検では変えない。"]
    return "\n".join(out)


def edge_streak(prev: dict, edge: dict) -> int:
    """AI の効きの 🟡/🔴 が何週続いたか。過去ペーパートレードの最終日（毎週の研究で進む）が変わったときだけ数える
    （手動の実行で同じ週を2回数えないため。§105 の「4週」）。"""
    if edge["status"] not in ("caution", "alert"):
        return 0
    if edge.get("end") and edge.get("end") == prev.get("edge_end"):
        return max(prev.get("edge_streak", 0), 1)
    return prev.get("edge_streak", 0) + 1


def should_notify(items: list[dict], prev: dict, streak: int = 0) -> list[dict]:
    """知らせるもの: 🔴 は毎回、🟡 は前の週から状態が変わったときだけ（ライブラリは新しい提案を作ったときだけ）。
    AI の効きの 🟡 は4週続いたときだけ（§105）。"""
    out = []
    old = prev.get("statuses", {})
    for i in items:
        if i["status"] == "alert":
            out.append(i)
        elif i["status"] == "caution":
            if i["key"] == "edge":
                if streak >= 4 > prev.get("edge_streak", 0):   # 4週目に入ったときに1回だけ
                    out.append(i)
            elif i["key"] == "deps":
                if i.get("new_proposal"):   # 同じ提案を毎週は知らせない
                    out.append(i)
            elif old.get(i["key"]) != "caution":
                out.append(i)
    return out


def _notify(cfg: dict, title: str, text: str, dry_run: bool) -> list[str]:
    if dry_run:
        log.info("[dry-run] 通知: %s / %s", title, text[:200])
        return []
    from . import notify
    return notify.send_text(cfg, title, text)


def _summary_md(md: str) -> None:
    p = os.environ.get("GITHUB_STEP_SUMMARY")
    if p:
        with open(p, "a") as f:
            f.write(md + "\n")


def run_deps(cfg: dict, gh: GitHub, repair: bool, verify: bool, base_canary: dict | None) -> tuple[dict, dict | None]:
    up = cfg.get("upkeep") or {}
    req = (ROOT / "requirements.txt").read_text()
    d = deps_check(req, workflow_pythons(ROOT), str(up.get("local_python", LOCAL_PYTHON)), repair=repair)
    it = deps_item(d)
    prop = None
    if d["candidates"] and verify:
        new = apply_candidates(req, d["candidates"])
        v = verify_requirements(new, base_canary=base_canary, free=tuple(c["name"] for c in d["candidates"]))
        if v.get("hash_drift"):   # §159: PR は作らず、🔴 で毎回知らせる（「検証の失敗」に埋もれさせない）
            from .lockfile import describe_drift
            names = "、".join(f"{x['name']} {x['version']}" for x in v["hash_drift"])
            it.update(status="alert", summary=f"🚨 ハッシュが今の lock と違う（版は同じ）: {names}。lock を作らず、更新の PR も作らなかった",
                      action="自動では受け入れない。下の前後の sha256 とファイル名を見て、PyPI のその版の様子を人が確かめる"
                             "（ファイル名が同じなら差し替えのおそれ、違うなら同じ版に別の wheel が足された可能性）。確かめるまで lock を作り直さない",
                      hash_drift=v["hash_drift"])
            it["details"] += ["ハッシュの違い: " + describe_drift(x) for x in v["hash_drift"]]
            return it, None
        cmp_ok, cmp = (False, "比べていない")
        if v["ok"] and v.get("canary") and base_canary and base_canary.get("yahoo_ok"):
            a = next(p for p in base_canary["probes"] if p["name"] == "Yahoo 株価").get("closes", {})
            b = next(p for p in v["canary"]["probes"] if p["name"] == "Yahoo 株価").get("closes", {})
            cmp_ok, cmp = compare_closes(a, b)
        elif v["ok"] and not (base_canary and base_canary.get("yahoo_ok")):
            cmp_ok, cmp = True, "今の版では Yahoo から取れないので比べられない（新しい版で取れることが修復の目的）"
        it["details"].append("新しい版の検証: " + "・".join(f"{'✅' if s['ok'] else '🔴'}{s['name']}" for s in v["steps"]) + f"・株価の一致 {cmp}")
        if v["ok"] and cmp_ok:
            prop = propose_update(gh, ROOT, new, d["candidates"], v, cmp)
            it["new_proposal"] = bool(prop.get("created") or (gh.dry_run and not prop.get("note", "").startswith("同じ")))
            it["details"].append(f"提案: {prop.get('url') or prop.get('compare')}" + (f"（{prop['note']}）" if prop.get("note") else ""))
            it["action"] = "PR の中身を見てマージする" + ("" if prop.get("url") or gh.dry_run or prop.get("note", "").startswith("同じ")
                                                    else "（PR が作れなかったので、比較ページから作る）")
        else:
            failed = [s for s in v["steps"] if not s["ok"]]
            it["status"] = "info"
            it["summary"] += "（新しい版の検証が通らないので今の版のまま）"
            it["details"] += [f"通らなかった手順 {s['name']}:\n```\n{s['tail'][-1500:]}\n```" for s in failed]
            if not cmp_ok and v["ok"]:
                it["details"].append(f"株価が一致しない: {cmp}")
    return it, prop


def weekly(cfg: dict, dry_run: bool = False, verify: bool = True) -> dict:
    from . import backup
    gh = GitHub(dry_run=dry_run)
    up = cfg.get("upkeep") or {}
    items, prop = [], None

    def guarded(key, title, fn):
        """1つの点検が落ちても、残りの点検とレポートは続ける（落ちたこと自体を ⚠️ で出す）。"""
        try:
            return fn()
        except Exception as e:
            log.exception("点検 %s が途中で失敗", key)
            return item(key, title, "error", f"点検そのものが失敗した（{type(e).__name__}: {str(e)[:200]}）",
                        action="upkeep.py を直す（この Issue を Claude Code に渡せる）")

    c = guarded("canary", "外部データ源", lambda: canary(cfg))
    if c.get("key") == "canary":   # 点検そのものが落ちた
        items.append(c)
        c = None
    else:
        items.append(canary_item(c))

    def _deps():
        nonlocal prop
        it, prop = run_deps(cfg, gh, repair=not (c or {}).get("yahoo_ok", True), verify=verify and c is not None, base_canary=c)
        return it
    items.append(guarded("deps", "ライブラリ", _deps))
    items.append(guarded("runtime", "Python の版", lambda: runtime_item(workflow_pythons(ROOT), str(up.get("local_python", LOCAL_PYTHON)))))
    items.append(guarded("actions", "GitHub Actions の部品", lambda: actions_item(gh)))
    bt_p = cfg["data"]["db_path"].parent / "backtest.json"
    bt = None
    try:
        bt = json.loads(bt_p.read_text()) if bt_p.exists() else None
    except Exception as e:
        log.warning("backtest.json を読めません: %s", e)
    seeds = None
    try:
        sp = cfg["data"]["db_path"].parent / "stop_seeds.json"
        seeds = json.loads(sp.read_text()) if sp.exists() else None
    except Exception as e:
        log.warning("stop_seeds.json を読めません: %s", e)
    items.append(guarded("edge", "AI の効き（選ぶ力）", lambda: edge_report(bt, seeds, seeds_job_failure(gh))))
    items.append(guarded("keepalive", "定時実行の60日停止", lambda: keepalive_item(backup.days_since_push(ROOT))))

    issue = gh.find_issue(REPORT_TITLE)
    prev = read_state(issue)
    edge = next(i for i in items if i["key"] == "edge")
    streak = edge_streak(prev, edge)
    notify_items = should_notify(items, prev, streak)
    state = dict(statuses={i["key"]: i["status"] for i in items}, updated=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 edge_streak=streak, edge_end=edge.get("end") or prev.get("edge_end"))
    md = render(items)
    _summary_md(md)
    body = with_state(md, state)
    try:
        if issue:
            gh.write("PATCH", f"repos/{gh.repo}/issues/{issue['number']}", dict(body=body))
        else:
            res = gh.write("POST", f"repos/{gh.repo}/issues", dict(title=REPORT_TITLE, body=body))
            issue = res or {}
    except Exception as e:
        log.warning("点検の Issue を書けません: %s", e)
    if notify_items:
        link = (issue or {}).get("html_url") or f"https://github.com/{gh.repo}/issues"
        text = "\n".join(f"{STATUS_ICON[i['status']]} {i['title']}: {i['summary']}" + (f"\n　→ {i['action']}" if i.get("action") else "") for i in notify_items)
        _notify(cfg, "🩺 KabuScout 自己保守", text + f"\n詳しく: {link}", dry_run)
    print(md)
    return dict(items=items, proposal=prop, notified=[i["key"] for i in notify_items], state=state, writes=gh.writes)


def triage_cmd(cfg: dict, run_id: int, dry_run: bool = False, verify: bool = True, repair_allowed: bool = True) -> dict:
    """失敗を先に Issue と通知で知らせ、そのあとで修復を試す（修復の途中で落ちても、失敗の知らせは届くように）。"""
    gh = GitHub(dry_run=dry_run)
    t = triage(gh, run_id)
    if t["kind"] == "none":
        log.info("実行 %s は失敗ではない（%s）。何もしない", run_id, t["conclusion"])
        return dict(triage=t, proposal=None, writes=gh.writes)
    md = triage_markdown(t)
    _summary_md(md)
    issue = gh.find_issue(FAILURE_TITLE)
    try:
        if issue:
            gh.write("POST", f"repos/{gh.repo}/issues/{issue['number']}/comments", dict(body=md))
        else:
            head = ("本番の定時実行（daily・weekly-research・us-monthly・backup-drill）が失敗するたびに、自己保守（upkeep.yml）が"
                    "原因を分類してここに追記します。直ったら閉じてください（次の失敗で新しく開きます）。\n\n")
            issue = gh.write("POST", f"repos/{gh.repo}/issues", dict(title=FAILURE_TITLE, body=head + md)) or {}
    except Exception as e:
        log.warning("失敗の Issue を書けません: %s", e)
    link = (issue or {}).get("html_url") or t["url"]
    repairing = t["repair"] and repair_allowed
    _notify(cfg, f"🔧 KabuScout: {t['name']} が失敗", f"分類: {t['title']}\n→ {t['action']}" +
            ("\n自動の修復（新しい版のライブラリ）を試しています。結果は Issue に追記します" if repairing else "") + f"\n詳しく: {link}", dry_run)
    print(md)
    prop = None
    if repairing:
        it = None
        try:
            c = canary(cfg)
            it, prop = run_deps(cfg, gh, repair=True, verify=verify, base_canary=c)
            note = ("**自動の修復**: " + canary_item(c)["summary"] + " / " + it["summary"] + "\n" + "\n".join(f"- {d}" for d in it["details"][-3:]))
        except Exception as e:
            note = f"**自動の修復**: 途中で失敗した（{type(e).__name__}: {str(e)[:300]}）。手で直す"
        print(note)
        _summary_md(note)
        try:
            if issue and issue.get("number"):
                gh.write("POST", f"repos/{gh.repo}/issues/{issue['number']}/comments", dict(body=note))
            else:
                gh.writes.append(dict(method="NOTE", path="", body=dict(body=note))) if gh.dry_run else None
        except Exception as e:
            log.warning("修復の結果を Issue に書けません: %s", e)
        if it and it.get("hash_drift"):
            _notify(cfg, "🚨 KabuScout: ハッシュが今の lock と違う", it["summary"] + "\n→ " + it["action"] + f"\n詳しく: {link}", dry_run)
        if prop and (prop.get("url") or prop.get("created")):
            _notify(cfg, "🔧 KabuScout: 修復の提案", f"{prop.get('title')}\n{prop.get('url') or prop.get('compare')}", dry_run)
    elif t["repair"]:
        print("lock（requirements.lock）が入らなかったので、自動の修復は試さない（lock から入れられる状態になってから）")
    return dict(triage=t, proposal=prop, writes=gh.writes)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kabuscout.upkeep")
    ap.add_argument("command", choices=["weekly", "triage", "canary", "deps"])
    ap.add_argument("--dry-run", action="store_true", help="Issue・PR・通知を書かずに、書く内容だけ表示する")
    ap.add_argument("--no-verify", action="store_true", help="ライブラリの新しい版の検証（仮想環境・pytest・カナリア）をしない")
    ap.add_argument("--repair", action="store_true", help="deps: 出たばかりの版も候補にする（取得が壊れたとき）")
    ap.add_argument("--no-repair", action="store_true", help="triage: 自動の修復を試さない（ライブラリが全部は入らなかったとき）")
    ap.add_argument("--run-id", type=int)
    ap.add_argument("--json", help="結果を JSON で保存する")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    from .config import load_config
    cfg = load_config()
    dry = a.dry_run or os.environ.get("UPKEEP_DRY_RUN") == "1"
    if a.command == "canary":
        res = canary(cfg)
        print(render([canary_item(res)]))
    elif a.command == "deps":
        c = canary(cfg) if not a.no_verify else None
        gh = GitHub(dry_run=dry)
        it, prop = run_deps(cfg, gh, repair=a.repair, verify=not a.no_verify, base_canary=c)
        res = dict(item=it, proposal=prop, writes=gh.writes)
        print(render([it]))
    elif a.command == "triage":
        if not a.run_id:
            sys.exit("--run-id が必要です")
        res = triage_cmd(cfg, a.run_id, dry_run=dry, verify=not a.no_verify, repair_allowed=not a.no_repair)
    else:
        res = weekly(cfg, dry_run=dry, verify=not a.no_verify)
    if a.json:
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False, default=str, indent=1))
    if a.command == "canary" and not res["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
