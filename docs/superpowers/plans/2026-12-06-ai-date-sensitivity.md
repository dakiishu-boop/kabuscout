# AI の日付への敏感さ（kabuscout・第1段）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 本番と同じ形（3つの種の平均・2019年に100万円で開始）の kabuscout の過去ペーパートレードを、外す日×種の格子で揺らします。「指数に勝つか」「2段目を超えないか」の答えが変わらないかを、事前に決めた基準で判定し、ジャーナルに書きます。

**Architecture:**
- 研究用のモジュール `research/date_sens.py` を1つ作ります。
- 種ごとに、年ごとの学び直しの「3つのモデルの生の予測」を保存します。3つの種の平均は、あとからその予測を組み合わせて作ります。
  - 組み合わせには、本番の `learner.predict` をそのまま通します。予測を返すだけの作り物のモデルを渡すので、本番の計算と同じになります。
  - これで、外す日の組1つにつき学習は15本で済みます。
- 判定は、結果の JSON を集める純粋な関数で行います。本番のコードは変えません。

**Tech Stack:** Python 3、pandas、numpy、scikit-learn 1.6.1（HistGradientBoosting）、pytest。

**Spec:** `docs/superpowers/specs/2026-12-06-ai-date-sensitivity-criteria-design.md`

## Global Constraints

- 本番のファイル（`data/pool.parquet`・`strategy_params.json`・DB・`backtest.json`）には書かない。作ったものは `data/research_cache/date_sens/` の下にだけ置く。
- 外す日: ふつうの取引日を **102日**。2002年からデータの最後の年まで、各年のふつうの取引日の数に比例させる（最大剰余で丸める）。データの最後の日と、本番の休場日（`data.closed_days`）は選ばない。本番の休場日は、それとは別にそのまま外す。
- 外す日の組の乱数: `numpy.random.default_rng(2000 + j)`（j=0〜19）。
- 種: 0〜14。組は {0,1,2}・{3,4,5}・{6,7,8}・{9,10,11}・{12,13,14}。種 s のモデルの `random_state` は `42 + s`。
- 口座: `backtest.simulate` を、2019-01-01 以降の予測だけで回す（100万円・本番の config）。年ごとの学び直しは `start_year=2019` から（2019年より前の口座は使わない）。
- 指数: S&P500（`core_indices.parquet` の `spx_tr × usdjpy`、`core.index_returns_jpy` と同じ、信託報酬年0.1%）。
  - 判定に使う値: 最後の日にまとめて売り、利益に 20.315%。
  - 参考の値: 非課税（NISA）。
- AI 側: `backtest._stats(...)["after_tax"]`。
- 2段目の線: 本番の `backtest.json` の `stats.ai.max_dd`（正の数にする）＋0.10。休場日の修正（PR #44）の後に作り直したものに限る。研究の最初に1回読んで固定する。
- 判定:
  - まず50回（j=0〜9）。両方の問いで50回すべて同じ答え、かつ |指数との差の平均| ≥ 3σ、かつ（線 − |最大下落|の平均）≥ 3σ_dd なら、そこで止めて合格。
  - それ以外は j=10〜19 を足して100回にする。両方の問いで95回以上が同じ答えなら合格。

## Review Focus

1. **データの写しが途中で変わる**: 回の始めと終わりで指紋が違ったら、その回は集計から外し、別に数える（σ を混ぜない）。→ Task 5 の `summarize` のテスト。
2. **止まったあとの再開**: 結果ファイルが既にある種・組は飛ばす。書きかけのファイルは残らない（一時ファイルに書いてから名前を変える）。→ Task 4 のテスト。
3. **2段目の線が修正前の backtest.json から読まれる**: 作成日時が 2026-12-06 08:39 JST より前なら、研究を始めずに止める。→ Task 1 のテスト。
4. **外す日が休場日や最後の日に当たる**: 選ぶ日に、本番の休場日と最後の日が入らない。→ Task 2 のテスト。
5. **指数の系列が口座の期間を覆っていない**: 2019-01-01 より後に始まる、または口座の最後の日より前に終わっていたら、エラーで止める（0で埋めて勝ち負けを出さない）。→ Task 3 のテスト。

---

### Task 1: データの写しと、始める日の固定値

**Files:**
- Create: `research/date_sens.py`（この Task では写しと固定値の部分だけ）
- Test: `tests/test_date_sens.py`

**Interfaces:**
- Produces:
  - `SNAP: Path = ROOT / "data/research_cache/date_sens/snap"`
  - `fingerprint(snap: Path) -> str`: §111 の fp.py と同じ材料（`prices/*.parquet`、pool 以外の `*.parquet`、`edinet/`、`jquants/`、`strategy_params.json`、`config.yaml`、universe の code・sector33）。sha256 の先頭16文字。
  - `stop_line(backtest_json: Path, fixed_after: str = "2026-12-06T08:39:00+09:00") -> dict`: `{"line": float, "review": float, "created": str, "data_end": str}` を返す。ファイルの作成時刻が fixed_after より前なら `SystemExit`。
  - `freeze(snap: Path) -> dict`: line・指紋・`learning.model_params`・`learning.specialists`・データの最後の日を `date_sens/frozen.json` に書く。既にあれば読むだけにして、上書きしない。

- [ ] **Step 1: 失敗するテストを書く**
  - `test_stop_line_adds_ten_points`: max_dd −0.286 の json → line 0.386、review 0.286。
  - `test_stop_line_refuses_pre_fix`: 作成時刻 2026-12-03 の json → `SystemExit`。
  - `test_freeze_does_not_overwrite`: 2回目の `freeze` で、line を変えた json を渡しても frozen.json の line が変わらない。
  - 作成時刻は json の `generated`（または `created`）の欄から読む。どちらも無ければファイルの mtime を使う。
- [ ] **Step 2:** `pytest tests/test_date_sens.py -k "stop_line or freeze" -v` → FAIL（モジュールが無い）。
- [ ] **Step 3:** 上の3つの関数と `fingerprint` を実装する。
- [ ] **Step 4:** 同じコマンド → PASS。
- [ ] **Step 5: 写しを作る**（手作業、コマンドは実装者が書く）
  1. `git clone -b latest git@github.com:dakiishu-boop/kabuscout-backup.git data/research_cache/date_sens/backup`
  2. `SNAP/config.yaml` を、main（PR #44 を含む）の config.yaml から、データの場所だけ `SNAP/data` に向けて作る（`tests/conftest.make_cfg` と同じ書き換え）。
  3. `backup.restore(load_config(SNAP/"config.yaml"), backup_dir)` を呼ぶ。
  4. 株価（`prices/`）とほかの parquet（`tdnet*.parquet`・`macro.parquet`・`forecast.parquet`・`core_indices.parquet` など、pool 以外）・`edinet/` は、この Mac の `/Users/enomotodaiki/claude株学習/data/` から写す（バックアップに入っていないため）。
- [ ] **Step 6: 確かめる**
  - backup の `backtest.json` が PR #44 の後のものか。違えば、ここで止めてユーザーに伝える（research.yml の backtest を手で走らせるかどうかはユーザーが決める）。
  - `freeze(SNAP)` を実行し、frozen.json の中身を表示する。
  - `model_params` が葉15・最小200行かも見る（§6 の b に使う。今回は書くだけ）。
- [ ] **Step 7: ジャーナルに §115 を足す**: 「判定の基準（結果を見る前に commit）」として、spec へのリンクと、frozen.json の値（line・指紋・backup の日付・model_params）を書く。
- [ ] **Step 8: commit**: `git add research/date_sens.py tests/test_date_sens.py docs/JOURNAL.md && git commit -m "date_sens: snapshot, frozen stop line (journal §115)"`

### Task 2: 外す日の選び方

**Files:**
- Modify: `research/date_sens.py`
- Test: `tests/test_date_sens.py`

**Interfaces:**
- Consumes: `kabuscout.data.closed_days(close) -> DatetimeIndex`
- Produces:
  - `pick_days(index: pd.DatetimeIndex, closed: pd.DatetimeIndex, n: int = 102, seed: int = 2000) -> pd.DatetimeIndex`: 年ごとの割り当ては最大剰余で決める。
  - `patch_closed_days(extra: pd.DatetimeIndex) -> contextmanager`: その間だけ `data.PriceStore.closed_days` が「本物 ∪ extra」を返す（§111 の台本は置き換えていたので、そこを直す）。

- [ ] **Step 1: テストを書く**（作り物の 2002-01-01〜2026-11-30 の営業日の暦で）
  - `test_pick_days_count_and_exclusions`: 102日ちょうど。closed と最後の日を含まない。重複が無い。
  - `test_pick_days_proportional`: 各年の数が「102 × その年のふつうの日 ÷ 全体」の切り捨てか切り上げ。合計102。
  - `test_pick_days_deterministic`: 同じ seed なら同じ日、2000 と 2001 なら違う日。
  - `test_patch_keeps_real_closed`: patch の中で `closed_days()` が本物と extra の両方を含む。抜けると元に戻る。
- [ ] **Step 2:** `pytest tests/test_date_sens.py -k "pick_days or patch" -v` → FAIL。
- [ ] **Step 3:** 実装する。
- [ ] **Step 4:** 同じコマンド → PASS。
- [ ] **Step 5:** commit。

### Task 3: 種ごとの生の予測・3つの種の平均・口座と指数

**Files:**
- Modify: `research/date_sens.py`
- Test: `tests/test_date_sens.py`

**Interfaces:**
- Consumes:
  - `learner.fit_models`、`learner._parts`、`learner.predict`、`learner.agreement`、`learner.specialists(cfg)`、`learner.model_params(cfg)`
  - `backtest.walk_forward` の区切り方（purge = 学習の日付の後ろから H 番目）
  - `backtest.simulate`、`backtest._stats`、`core.load_indices` の保存ファイル（ネットには行かない）、`core.index_returns_jpy`
- Produces:
  - `seed_parts(cfg, ds, seed: int, start_year: int = 2019) -> pd.DataFrame`:
    - `backtest.walk_forward` と同じ年の区切りで学ぶ。モデルは `fit_models(tr, cfg, params=dict(model_params(cfg), random_state=42+seed), specialists_=[])`。
    - 採用済みの専門モデルも、同じ params で `fit_models(sub, cfg, params, specialists_=[])` として作る（`SPECIALIST_MIN` 未満なら作らない）。
    - 判定する行ごとに、列 `p_win・p_ret・p_rank` と、専門モデルがあれば `sp_{k}_win・sp_{k}_ret・sp_{k}_rank` を付ける。ほかに `_lab.KEEP` の列も持たせる。
  - `ensemble(parts: list[pd.DataFrame]) -> pd.DataFrame`:
    - 種ごとの値を、`_Fixed` という作り物のモデル（`predict_proba`・`predict` が保存した値を `X.index` で引いて返すだけ）に包む。
    - `{"members": [...], "spec": {k: {"members": [...]}}, "features": [...]}` を作り、`learner.predict` と `learner.agreement` に通す。
    - `prob`・`win_prob`・`agreement` を付けて返す。
  - `account_2019(cfg, preds, cal) -> dict`: `{"after_tax": float, "max_dd": float, "cagr": float, "yearly": {...}}`。preds は `date >= 2019-01-01` に絞る。
  - `index_cagr(ix, cal, start, end, tax: float | None) -> float`:
    - tax あり: `((1 + (V_end/V_start − 1)(1 − tax)) ** (1/年数)) − 1`
    - tax=None: 非課税
    - 系列が [start, end] を覆わなければ `ValueError`

- [ ] **Step 1: テストを書く**
  - `test_ensemble_equals_production_three_seeds`: 作り物の候補表（conftest の panel から作るか、ランダムな特徴量の小さな表）で、次の2つが一致する（`np.allclose`）。
    - `ensemble([seed_parts の1年分 for s in 0,1,2])` の prob と win_prob
    - `learner.predict(learner.fit_models(tr, cfg, seeds=3, specialists_=[]), te)`
    - 必要なら、学習と判定を1年に絞る小さな `walk_forward` の入口を `seed_parts` に持たせる（`years=` 引数）。
  - `test_ensemble_with_specialist`: `SPECIALIST_MIN` を小さくして専門モデル1つを入れ、同じ一致を確かめる。本番の `fit_models(..., seeds=3)` は、専門モデルの種を `random_state=42+k` で作る。
  - `test_index_cagr_tax`: 2年で2倍になる系列 → 税ありは `sqrt(1+0.79685)−1`、非課税は `sqrt(2)−1`。
  - `test_index_cagr_refuses_short_series`: 系列が 2019-03-01 から始まる → `ValueError`。
- [ ] **Step 2:** `pytest tests/test_date_sens.py -k "ensemble or index_cagr" -v` → FAIL。
- [ ] **Step 3:** 実装する。
- [ ] **Step 4:** 同じコマンド → PASS。
- [ ] **Step 5:** commit。

### Task 4: 格子を回す台本（再開できる）

**Files:**
- Modify: `research/date_sens.py`（`main()` と CLI）
- Test: `tests/test_date_sens.py`

**Interfaces:**
- Consumes: Task 1〜3 のすべて、`_lab.build_pool`・`_lab.dataset`・`_lab.calendar`・`_lab.universe`
- Produces:
  - `run_dayset(j: int | None, seeds=range(15), groups=GROUPS) -> list[Path]`:
    - j=None は基準（外す日なし）。
    - 外す日を選ぶ → patch → シグナル表（名前 `ds_j{j}` / `ds_base`）→ 種ごとに `seed_parts`。保存先は `date_sens/parts_j{j}_s{s}.parquet`。既にあれば読む。
    - 組ごとに `ensemble` → `account_2019` → 結果を `date_sens/r_j{j}_g{g}.json` に書く。
    - 結果の欄: `j, g, seeds, days, fp, fp_end, pool_rows, ai_after_tax, idx_taxed, idx_nisa, gap, gap_nisa, max_dd, line, beats, within`。
    - 組の結果が揃ったら、その j のシグナル表と parts を消す（容量のため）。
  - `GROUPS = [(0,1,2),(3,4,5),(6,7,8),(9,10,11),(12,13,14)]`
  - CLI:
    - `python research/date_sens.py run --from 0 --to 9 --base`: 基準と j=0〜9。
    - `python research/date_sens.py run --from 10 --to 19`
    - `python research/date_sens.py judge`
  - 書き込みはすべて「一時ファイル → `os.replace`」。

- [ ] **Step 1: テストを書く**
  - `test_run_dayset_skips_done`: `r_j0_g*.json` が全部ある j=0 で `run_dayset(0)` を呼ぶと、`seed_parts` が1回も呼ばれない（monkeypatch で数える）。
  - `test_atomic_write`: 書き込みの途中で例外を起こしても、`r_*.json` が残らない。
- [ ] **Step 2:** `pytest tests/test_date_sens.py -k "run_dayset or atomic" -v` → FAIL。
- [ ] **Step 3:** 実装する。
- [ ] **Step 4:** 同じコマンド → PASS。全体も `pytest -q` → 既存191件＋新規すべて PASS。
- [ ] **Step 5: 1本だけ時間を測る**: `run --base` のうち種0だけで、シグナル表と学び直しにかかる時間をログから読む。50回の見積もり（基準＋10組）をジャーナル §115 に書く。
- [ ] **Step 6:** commit。

### Task 5: 判定と記述

**Files:**
- Modify: `research/date_sens.py`
- Test: `tests/test_date_sens.py`

**Interfaces:**
- Consumes: `r_j*_g*.json`、`frozen.json`
- Produces: `judge(results: list[dict], line: float, n_stage: int) -> dict`
  - `results` は基準（j=None）を含まないもの。
  - 返す欄:
    - `verdict`: `"pass_early" | "continue" | "pass" | "fail"`
    - 2つの問いの多数派の答えと、その数
    - `gap` の平均・σ・5%点・95%点
    - `max_dd` の平均・σ・95%点、線までの距離
    - `z_gap = |平均|/σ`、`z_dd = (line − 平均|dd|)/σ_dd`
    - `excluded_fp`: 指紋が違って外した回の数
    - 分散分解（外す日の組・種の組・残り、2元配置で1組1回）と、`rho = σ²_day / (σ²_day + σ²_resid)`
    - 基準との差（同じ種の組どうしの差の平均）と、基準の値が分布の何%点にあるか
  - 判定のルール:
    - `n_stage=50`: 全部同じ、かつ z_gap ≥ 3、かつ z_dd ≥ 3 → `pass_early`。それ以外は `continue`。
    - `n_stage=100`: 両方の問いで多数派が 95 以上 → `pass`。それ以外は `fail`。

- [ ] **Step 1: テストを書く**（作り物の結果で）
  - `test_judge_early_pass`: 50回すべて gap≈−8±1、dd≈−0.20±0.02、line 0.386 → `pass_early`。
  - `test_judge_early_continue_on_one_flip`: 1回だけ gap>0 → `continue`。
  - `test_judge_early_continue_on_thin_margin`: 全部負けでも、z_gap=2.5 → `continue`。
  - `test_judge_100`: 94/100 → `fail`、95/100 → `pass`。
  - `test_judge_drops_changed_fingerprint`: fp ≠ fp_end の回は数えず、`excluded_fp` に入る。
- [ ] **Step 2:** `pytest tests/test_date_sens.py -k judge -v` → FAIL。
- [ ] **Step 3:** 実装する。CLI の `judge` は、ある分だけ集めて、50回か100回かを自分で決める。Markdown の表を出す。
- [ ] **Step 4:** 同じコマンド → PASS。
- [ ] **Step 5:** commit。PR を作る（研究だけの変更。テストが通れば、マージの決まりに従う）。

### Task 6: 回して、ジャーナルに書く

- [ ] **Step 1:** `caffeinate -i .venv/bin/python research/date_sens.py run --from 0 --to 9 --base` を裏で回す。止まったら同じコマンドで続きから回る。
- [ ] **Step 2:** 終わったら `judge` を1回だけ実行する。
- [ ] **Step 3:** `pass_early` でなければ、`run --from 10 --to 19` を回してから、`judge` を実行する。
- [ ] **Step 4:** ジャーナル §115 に結果を書く。
  - 判定
  - 数字の表
  - 事前の見込みとの比較
  - 分散分解と ρ（§111 の 0.00・幅 0〜0.55 と並べる）
  - 基準との差（§111 の −3.7pt とは条件が違うので、並べて書くだけ）
- [ ] **Step 5:** `fail` のときは、ここで止めてユーザーに報告する。直す段（spec §6）は別の計画にする。
- [ ] **Step 6:** commit と PR。

## 今回の外

- spec §6（直す段）。不合格のときだけ、別の計画で行う。
- autotrade。
- 口座を始める日をずらすこと。
