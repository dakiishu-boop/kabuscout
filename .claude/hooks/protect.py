#!/usr/bin/env python3
"""PreToolUse フック（夜間の自律実行用の安全柵）。

Edit / Write / Bash の前に呼ばれ、守るファイルへの書き込み・変更と、main への push / merge を exit 2 で止める。
- Edit / Write: tool_input.file_path が守るパスに当たれば止める。
- Bash: コマンド文字列に守るパスが含まれれば止める（読むだけのコマンドも止まる。保守的な側に倒している）。
  文字列で照合するだけなので、python の中で組み立てたパスへの書き込みまでは見抜けない（限界）。
守るパスを変えるときは、このファイルと .claude/settings.json 自体も守られているので、人が手で直す。
"""
import json
import os
import re
import sys

# 守るパス（リポジトリ直下からの相対パス）。末尾が / のものはその配下すべて
PROTECTED = [
    "autotrade/",                       # 自動ペーパー口座（触らない約束）
    ".env",                             # 秘密情報（.env.example なども含めて止める）
    "config.yaml",                      # 本番の設定（止める線の段数・資金・合意モードなど）
    "shadow.yaml",                      # 影の候補の事前登録（結果を見てから変えない）
    "usscout.yaml",                     # 米国版の本番設定
    "kabuscout/risk.py",                # 止める線（stop_lines は config の固定値・STOP_MARGIN・提案用の stop_lines_auto）
    "data/backtest.json",               # 止める線1段目の元（stats.ai.max_dd）
    "data/stop_seeds.json",             # 止める線1段目の元（種7つの最悪 worst_dd）
    "data/strategy_params.json",        # 研究ループが採用した本番のパラメータ
    ".github/workflows/daily.yml",      # 本番の毎日の実行
    ".github/workflows/research.yml",   # 本番の研究・backtest・stop-seeds
    ".github/workflows/upkeep.yml",
    ".github/workflows/us-monthly.yml",
    ".github/workflows/us-research.yml",
    ".github/workflows/backup-drill.yml",
    ".github/workflows/autotrade-lab.yml",
    ".claude/settings.json",            # この柵そのもの
    ".claude/hooks/",
]


def _rel(path: str, root: str) -> str:
    p = os.path.normpath(os.path.join(root, path)) if not os.path.isabs(path) else os.path.normpath(path)
    r = os.path.normpath(root)
    return os.path.relpath(p, r) if p.startswith(r + os.sep) or p == r else p


def _hit_path(rel: str) -> str | None:
    rel = rel.replace(os.sep, "/")
    for g in PROTECTED:
        if g.endswith("/"):
            if rel.startswith(g) or ("/" + g) in ("/" + rel):
                return g
        elif g == ".env":
            if os.path.basename(rel).startswith(".env"):
                return g
        elif rel == g or rel.endswith("/" + g):
            return g
    return None


def _hit_command(cmd: str) -> str | None:
    for g in PROTECTED:
        if g == ".env":
            if re.search(r"(^|[\s/'\"=])\.env(\b|$)", cmd):
                return g
        elif g == "config.yaml":
            if re.search(r"(^|[\s/'\"=])config\.yaml", cmd):
                return g
        elif g in cmd:
            return g
    # main への push
    if re.search(r"\bgit\b[^;&|]*\bpush\b", cmd):
        if re.search(r"\bpush\b[^;&|]*(\s|:|/)(main|master)(\s|$|;|&|\|)", cmd) or re.search(r"--(all|mirror)\b", cmd):
            return "git push to main"
    # main へのマージ（ローカルの git merge は main の上で行うもの・main を取り込む向きを問わず止める）
    if re.search(r"\bgit\b[^;&|]*\bmerge\b", cmd):
        return "git merge"
    # GitHub 上のマージ（PR のマージ・auto merge・merges API）
    if re.search(r"pulls/\d+/merge\b|/merges\b|auto_merge|\bpr\s+merge\b", cmd):
        return "PR merge"
    return None


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except Exception:
        return 0
    tool = data.get("tool_name", "")
    ti = data.get("tool_input") or {}
    root = os.environ.get("CLAUDE_PROJECT_DIR") or data.get("cwd") or os.getcwd()
    hit = None
    if tool in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
        fp = ti.get("file_path") or ti.get("notebook_path") or ""
        if fp:
            hit = _hit_path(_rel(fp, root))
    elif tool == "Bash":
        hit = _hit_command(ti.get("command", ""))
    if hit:
        print(f"[protect] 止めました: {tool} が守る対象「{hit}」に触れます（夜間の自律実行の約束）。"
              "人が手で行ってください。", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
