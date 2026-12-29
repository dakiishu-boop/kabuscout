# バックアップと復元の手順

## 何がどこにあるか

- 毎日の実行と週末の研究は、`data/` を GitHub Actions のキャッシュで引き継いでいます。
- キャッシュは**7日間使われないと消えます**。
- 取り直せないデータは、毎日の実行が成功したあとに、private のリポジトリ **dakiishu-boop/kabuscout-backup** に控えています（`kabuscout/backup.py`）。
  - 控えているもの:
    - kabuscout.db（ペーパートレード・通知・モデルの記録）
    - scored/（全候補の予測）
    - flows/（信用残・空売り・品貸料）
    - tdnet_xbrl/（決算短信の数値）
    - tdnet.parquet（適時開示の題名）
    - jquants/
    - strategy_params.json（研究ループが採用した設定・影の候補）
    - 小さい結果の JSON
  - 株価・シグナル表・モデルのファイルは取り直せるので控えていません。
  - J-Quants 由来のファイルがあるので、このリポジトリは**公開しないでください**。
- 控えは毎回1つのコミットにまとめ、次のブランチに上書きで置きます。ある日の控えが壊れていても、別の枠に前の分が残ります。

  | ブランチ | 中身 |
  |---|---|
  | `latest` | 最新 |
  | `daily-mon`〜`daily-fri` | 曜日ごと（約1週間分） |
  | `weekly-0`〜`weekly-3` | 週ごと（約1ヶ月分） |
  | `monthly-01`〜`monthly-12` | 月ごと（約1年分） |

- **試し戻し**: 毎月1日に `backup-drill` ワークフローが動きます。`latest` を一時フォルダに戻して、次の点を確かめ、結果を Discord に送ります。
  - 指紋（sha256）
  - DB が壊れていないか（integrity_check）
  - 行数
  - parquet が読めるか

  手動でも実行できます。Actions → backup-drill → Run workflow を押し、`backup_branch` で確かめる枠を選びます。

## キャッシュが消えたとき（毎日の実行が「Cache not found」で失敗し続ける）

失敗し続けるのは正しい動きです（空から作り直して控えを上書きしないため）。次の順に戻します。

1. GitHub の **Actions → weekly-research** を開きます。
   - 週末の研究は 2026-12-28 から止めてあります。「Enable workflow」が出ていたら、先に押して有効に戻します（止めたままでは動かせません）。
   - そのあと **Run workflow** を開きます。
2. 次のように設定して実行します。
   - **command**: `prices`
   - **restore_from_backup**: チェックを入れる
   - **backup_branch**: 通常は `latest`。壊れていたら `daily-…` などの前の枠
3. この実行が行うこと（6時間の上限があるのは研究用のワークフローだけなので、株価の全期間の取り直しはこちらで行います）:
   1. キャッシュが無いことを確かめる（キャッシュがある日は戻しません）
   2. 控えを確かめてから `data/` に戻す
   3. 株価を全期間取り直す
   4. 成功したらキャッシュと控えを保存する
4. 次の平日の毎日の実行から元に戻ります。
   - シグナル表とモデルは、最初の実行で自動的に作り直されます。
   - ペーパートレードの記録・全候補の記録・需給データは控えから戻っています。
5. 終わったら、weekly-research をまた止めます（右上の「…」→ **Disable workflow**）。止めないと、土日の研究が動き始めます。

手元の Mac で戻す場合は、次のコマンドを使います（`data/` にペーパートレードの記録があるときは `--force` が必要）。

```bash
git clone git@github.com:dakiishu-boop/kabuscout-backup.git -b latest /tmp/kabuscout-backup
```

```bash
python -m kabuscout restore --from /tmp/kabuscout-backup
```

## 定時実行が止まったとき（60日間 push が無い）

- 公開リポジトリは、60日間動きが無いと GitHub が定時実行を止めます。
- 最後の push から45日を過ぎると、毎日の実行が Discord で知らせます。そのときは何か1つ commit して push してください。
- 止まってしまったら、次の順に戻します。
  1. Actions の各ワークフローで「Enable workflow」を押します。
  2. 止まって7日以上たっていたら、キャッシュも消えています。上の手順で戻します。

## ライブラリの版（lock）

- クラウドの daily・research・upkeep・tests は、`requirements.lock`（版と sha256 を全部固定）から入れます（JOURNAL §147）。
  - `pip install --require-hashes -r requirements.lock`。tests は `requirements-dev.lock`、upkeep は `requirements-upkeep.lock` を足します。
  - PyPI に新しい版が出ても、lock を PR で上げるまで本番には入りません。
  - lock に無いもの・ハッシュが合わないものがあると、インストールの段階で止まります。
- 手元の Mac（Python 3.9）は今まで通り `requirements.txt` を使います。lab_*.yml などほかのワークフローも、まだ `requirements.txt` です。
- **更新は月に1回（月初めの週末、本番の時間帯と週末の研究を避ける）、PR で行います。** 手で版だけ書き換えないでください。
  1. Linux x86_64・Python 3.11 の使い捨ての仮想環境を作る（クラウドの Claude Code・Codespaces など）。
     ```
     python3.11 -m venv /tmp/lockenv
     /tmp/lockenv/bin/python scripts/make_lock.py requirements.txt requirements.lock
     /tmp/lockenv/bin/python scripts/make_lock.py requirements-dev.txt requirements-dev.lock
     ```
     - `requirements-upkeep.lock` の packaging は、`requirements-dev.lock` の packaging と同じ版・ハッシュにそろえる。
     - `requirements-triage.lock`（upkeep の triage で lock が入らないときに、知らせるのに要る分だけ）は、本番の lock にそろえて作り直す:
       `/tmp/lockenv/bin/python scripts/make_lock.py requirements-triage.txt requirements-triage.lock --keep requirements.lock --keep requirements-upkeep.lock`
     - lock 同士で版・ハッシュが食い違うと、tests（tests/test_lockfile.py）が落ちる。
     - `uv pip compile --python-version 3.11` は使わない（3.11.0 とみなして解くので、本番と違う版を選ぶことがある）。
  2. 前の lock との違い（上がった版）を PR に書く。tests の実行が通るのを確かめる。
  3. AI の学習・バックテストの結果が変わりうるもの（numpy・pandas・scikit-learn・scipy・joblib・pyarrow）が上がるときは、マージ前に研究用の時間帯で結果を見比べる。
  4. マージは承認を取ってから、本番の時間帯の外で行う。マージ後の最初の daily のログの「Successfully installed」が lock と同じかを見る。
- 自己保守（upkeep、毎週水曜）の版を上げる PR は、requirements.txt と一緒に requirements.lock も作り直します（JOURNAL §159）。
  - 上げるもののほかは今の lock の版にそろえます。そろえると解けないときだけ、上げるものの依存（その先も）を上げ、PR の本文に「⚠️ 依存もそろえずに解いた」と書きます。PR の本文の「lock で変わった版」を見てからマージしてください。
  - requirements.txt で版を決めていないもの（pyyaml・requests など）と間接の依存は、自己保守は上げません。上の月1回の更新で上げます。
  - 作り直した lock に、今の lock と版が同じなのに sha256 が違うものが1つでもあれば、lock を作らず、PR も作らずに「🚨 ハッシュが今の lock と違う」として毎回知らせます（`scripts/make_lock.py --keep` でも同じに止まります）。ファイル名が同じなら差し替えのおそれ、違うなら同じ版に別の wheel が足された可能性です。どちらも自動では受け入れないので、人が PyPI のその版を確かめてください。
- 本番の失敗のログに「THESE PACKAGES DO NOT MATCH THE HASHES」が出たら、自己保守は新しい版を試さずに「🚨 ハッシュの不一致」として知らせるだけにします。
  - PyPI の同じ版のファイルが差し替えられたか、途中で書き換えられたおそれがあります。ログの「Expected / Got」とライブラリ名を見て、PyPI のその版の様子を確かめるまで、lock を作り直したり再実行したりしないでください。
  - lock も triage 用の lock も入らないときは、ライブラリを使わない `scripts/notify_plain.py` が Discord・ntfy に決まった文だけを送り、upkeep の実行は失敗で終わります。

## 鍵

- 書き込みは、バックアップ用リポジトリだけに使える deploy key で行っています。
  - リポジトリ側: kabuscout-backup の Settings → Deploy keys の「kabuscout-actions」（書き込み可）
  - 本体側: Secrets の `BACKUP_DEPLOY_KEY`
- 鍵を作り直すときは、両方を入れ替えてください。

## TDnet の PDF（Mac の data/tdnet_pdf）

- 決算短信・業績予想の修正の PDF は、Mac の夜のジョブ（21:45、`com.kabuscout.pdfarchive`）が `data/tdnet_pdf/` に保存しています。
- 保存のあと同じジョブが、まだ控えていない PDF を **kabuscout-backup のリリース**（月ごとに `tdnet-pdf-YYYY-MM`）に tar で足します（`kabuscout/pdf_backup.py`）。
  - 前に送った tar は上書きしません。どの PDF がどの tar にあるかは、各リリースの `index.json` に書いてあります。
  - 送る前に毎回、リポジトリが private かを確かめます。
  - 控えに失敗しても PDF の保存はそのままです。次の晩に、まだ送っていない分をまとめて送ります（`logs/pdf_archive.log` に残ります）。
- 控えてあるか確かめる: `.venv/bin/python -m kabuscout.pdf_backup check`（`not_sent` と `missing_asset` が 0 なら全部あります）
- Mac が壊れた・新しくしたときの戻し方:

  ```bash
  .venv/bin/python -m kabuscout.pdf_backup restore
  ```

  リリースの tar を全部取ってきて `data/tdnet_pdf/` に戻し、`index.json` の sha256 と照らします（`bad` が 0 なら全部合っています）。すでにある PDF は上書きしません。

## 米国版のペーパー口座（usscout・毎月の自動実行）

- `us-monthly` ワークフロー（毎月1〜5日）のペーパー口座（作り物のお金）は、**kabuscout-backup の `usscout-state` ブランチ**にあります。
  - 中身: `paper_account.json`（本番の口座）、`trader_state.json`（どの判定日の注文を出したか）、`shadow/<戦略>/`（影の口座）、`last_run.json`（最後の実行の要約）
  - 毎回ふつうのコミットを1つ足します（上書きしない）。前の月の状態は git の履歴に残っています。
  - 毎日のバックアップ（backup.py）は `latest` などのブランチだけを上書きするので、このブランチには触りません。
- 口座が読めない実行は、新しい口座を作らずに赤く止まります（記録を消さないため）。
- ブランチが消えたとき: 前の状態が手元や別の写しにあれば、それを `usscout-state` ブランチとして戻すと続きから動きます。
  どこにも無ければ、README だけのブランチを作り直して、Actions → us-monthly → Run workflow で `init` にチェックを入れて実行します（記録はそこから新しく始まります）。
