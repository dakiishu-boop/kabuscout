#!/usr/bin/env bash
# 前向きの記録（§167）の一覧と表を、slow-book ブランチから読む・slow-book ブランチに足す（main には書かない）。
#   bash .github/scripts/slow_book_branch.sh read book            # main に入っている最初の一覧と、これまでの一覧を book/ に集める
#   bash .github/scripts/slow_book_branch.sh write book out/slow_book.md
# 一覧は1つの晩に1ファイルで、もうあるものは書き換えない。
set -euo pipefail
B=${BOOK_BRANCH:-slow-book}          # §168 の版2 の毎晩の一覧（fast-book.yml）は fast-book ブランチ
D=${BOOK_DIR-research/slow_book}     # main に入っている最初の一覧の置き場所。空なら、一覧はブランチにだけある
W=_$B
fetch() { git fetch -q --depth 1 origin "refs/heads/$B" 2>/dev/null; }
case "$1" in
  read)
    mkdir -p "$2"
    if [ -n "$D" ]; then cp "$D"/*.csv "$2/"; fi
    if fetch; then git archive FETCH_HEAD | tar -x -C "$2" --wildcards '20*.csv' 2>/dev/null || true; fi
    ls "$2"
    ;;
  write)
    rm -rf "$W"; git worktree prune
    if fetch; then
      git worktree add -q -B "$B" "$W" FETCH_HEAD
    else
      git worktree add -q --detach "$W"
      git -C "$W" checkout -q --orphan "$B"
      git -C "$W" rm -rfq .
    fi
    cp -n "$2"/20*.csv "$W/" || true          # もうある一覧は書き換えない
    cp "$3" "$W/README.md"
    git -C "$W" add -A
    if git -C "$W" diff --cached --quiet; then echo "変わった所はありません"; exit 0; fi
    git -C "$W" -c user.name="github-actions[bot]" -c user.email="41898282+github-actions[bot]@users.noreply.github.com" commit -q -m "前向きの記録（$B）を更新"
    git -C "$W" push -q origin "HEAD:refs/heads/$B"
    git -C "$W" log --oneline -1
    ;;
  *) echo "read か write を指定してください" >&2; exit 2;;
esac
