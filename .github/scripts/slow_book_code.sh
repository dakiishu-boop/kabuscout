#!/usr/bin/env bash
# 前向きの記録（§167）で使う本番のコードを、決めた commit の中身に差し替える（この実行の中だけ。main にも本番にも触れない）。
#   bash .github/scripts/slow_book_code.sh <commit の40桁>
# 差し替えるのは autotrade/・kabuscout/・config.yaml・requirements.lock の4つ。置き場所は変えないので、設定が指す data/（戻したキャッシュ）はそのまま。
# commit が取れなければ失敗で止まる。main のコードのまま続けることはしない。
set -euo pipefail
C=${1:?commit を指定してください}
P=(autotrade kabuscout config.yaml requirements.lock)
git cat-file -e "$C^{commit}" 2>/dev/null || git fetch -q --depth 1 origin "$C"
for p in "${P[@]}"; do git cat-file -e "$C:$p"; done     # 4つともあることを、消す前に確かめる
rm -rf "${P[@]}"                                          # main で後から足されたファイルを残さない
git checkout -q "$C" -- "${P[@]}"
if [ -n "${GITHUB_ENV:-}" ]; then echo "CODE_COMMIT=$C" >> "$GITHUB_ENV"; fi
echo "本番のコードを $C に固定しました"
