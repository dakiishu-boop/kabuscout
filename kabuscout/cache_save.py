"""daily.yml の最後に、data/ のキャッシュを保存する必要があるかを決める（ジャーナル §157）。

「処理済み」で終わった daily（同じ日の2回目の起動）も、約 0.9GB の data/ を丸ごと保存していた。リポジトリのキャッシュには
全体の上限があり、保存を増やすほど古いものが早く消える。次の実行が取り直せるファイルしか変わっていないときは保存しない。

- mark: キャッシュを戻した直後に、取り直せるもの（REFETCHED）以外の全部のファイルの指紋を書き出す
- check: 保存の直前に比べ、1つでも増えた・消えた・変わったら save=true。変わっていなければ save=false

迷ったら保存する側に倒す: 指紋が無い（バックアップから戻した日・mark の失敗）・読めない・知らないファイルが変わったときは保存する。
「処理済み」かどうかでは決めない。kabuscout が処理済みでも、1回目に autotrade が失敗していれば2回目で口座が進むため。

  python -m kabuscout.cache_save mark --mark FILE
  python -m kabuscout.cache_save check --mark FILE   （GitHub Actions の出力 save=true/false に書く）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from fnmatch import fnmatchcase
from pathlib import Path

# 変わっていても保存しなくてよいもの。増やすときは、次の実行が必ず取り直すか作り直すことをコードで確かめる
REFETCHED = (
    # 株価の四本値と出来高: 次の実行が10日以上前から取り直し、新しい値で上書きする（data.update_prices）。
    # 配当・分割・meta.json（全期間の取り直しの記録）はここに入れない＝変わったら保存する
    "prices/open.parquet", "prices/high.parquet", "prices/low.parquet", "prices/close.parquet", "prices/volume.parquet",
    "macro.parquet",         # 海外市場・為替: 毎回、全期間を取り直す（macro.update）
    "core_indices.parquet",  # 指数: 使うたびに全期間を取り直す（core.load_indices）
    "autotrade/report.json", "autotrade/report.md", "autotrade/report_*.md",  # 口座の状態（state*.json）から毎回作り直す表示
)


def refetched(rel: str) -> bool:
    return any(fnmatchcase(rel, pat) for pat in REFETCHED)


def fingerprints(root: Path) -> dict[str, str]:
    """取り直せるもの以外の、全部のファイルの SHA256（root からの相対パス → 指紋）。"""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and not refetched(rel):
            with open(p, "rb") as f:
                out[rel] = hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()
    return out


def changes(before: dict[str, str], after: dict[str, str]) -> list[str]:
    return sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))


def decide(root: Path, mark: Path) -> tuple[bool, str]:
    """(保存するか, 理由)。"""
    try:
        before = json.loads(Path(mark).read_text())
    except (OSError, ValueError):
        return True, "実行の前の指紋が無いので保存します"
    if not isinstance(before, dict) or not before:
        return True, "実行の前の指紋が空なので保存します"
    diff = changes(before, fingerprints(root))
    if diff:
        return True, f"取り直せないファイルが {len(diff)} 個変わったので保存します: " + ", ".join(diff[:10]) + (" ほか" if len(diff) > 10 else "")
    return False, f"変わったのは次の実行が取り直すファイルだけなので、保存しません（{len(before)} 個のファイルが同じ）"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="kabuscout.cache_save")
    ap.add_argument("command", choices=["mark", "check"])
    ap.add_argument("--mark", required=True, type=Path)
    ap.add_argument("--data", default=Path("data"), type=Path)
    a = ap.parse_args(argv)
    if a.command == "mark":
        fp = fingerprints(a.data)
        a.mark.write_text(json.dumps(fp))
        print(f"cache_save: {len(fp)} 個のファイルの指紋を書きました")
        return
    save, why = decide(a.data, a.mark)
    print(f"cache_save: {why}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"save={'true' if save else 'false'}\n")


if __name__ == "__main__":
    main()
