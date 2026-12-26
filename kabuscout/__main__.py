"""コマンドライン: python -m kabuscout <command>

  daily        日次スクリーニング（初回は全銘柄の履歴取得と初期学習も自動で行う）
  daily --force       処理済みの日付でも再実行
  daily --retrain     再学習を強制
  daily --no-notify   通知しない
  train        再学習だけ実行
  notify-test  通知チャネルのテスト送信
  status       データ・モデル・成績の状況
  site         Webページだけ作り直す（site/index.html・old.html）
  research     研究ループ（過去データで戦略の条件を調整）→ 再学習 → 過去ペーパートレード → 通知
  backtest     過去ペーパートレードだけ実行
  backup --repo-dir DIR   取り直せないデータを private のバックアップ用リポジトリ（checkout 済み）に送る
  restore --from DIR      バックアップ（checkout 済み）を確かめてから data/ に戻す（--force で上書き）
  backup-drill --from DIR 試し戻し（一時フォルダに戻して確かめる。結果を Discord に送る）
  remind-push  最後の push から45日を過ぎていたら Discord で知らせる（60日で定時実行が止まるため）
  shadow-due   影のモデルの学習し直しが要るか（GitHub Actions の出力 due=true/false に書く）
  shadow-train 影のモデルを学習し直す（要るものだけ。毎日の実行とは別の仕事で動かす）
"""
from __future__ import annotations

import argparse
import logging
import sys
import warnings

import pandas as pd

from . import data, learner, notify, paper
from .config import load_config
from .db import connect


def main(argv=None):
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(prog="kabuscout")
    ap.add_argument("command", choices=["daily", "train", "notify-test", "status", "site", "research", "backtest", "edinet", "jquants", "evaluate-jquants", "survivorship", "tdnet", "evaluate-edinet", "prices", "evaluate-forecast", "tdnet-xbrl", "tdnet-reasons", "research-ai", "flows", "backup", "restore", "backup-drill", "remind-push", "shadow-due", "shadow-train", "fill", "fills", "stop-seeds", "gates", "gates-report", "gates-g1-detail", "gates-rerun"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--no-notify", action="store_true")
    ap.add_argument("--no-collect", action="store_true", help="追加データ（決算・需給・適時開示）の収集をしない")
    ap.add_argument("--trials", type=int)
    ap.add_argument("--budget-min", type=float)
    ap.add_argument("--probe", action="store_true", help="J-Quants: どのデータが取れるかを確かめ直す")
    ap.add_argument("--repo-dir", help="backup: バックアップ用リポジトリの checkout 先")
    ap.add_argument("--from", dest="src", help="restore / backup-drill: バックアップの checkout 先")
    # fill: 実際の約定を記録する（data/real_fills.csv、手元だけ。fills.py・ジャーナル 78）
    ap.add_argument("--side", choices=["buy", "sell"])
    ap.add_argument("--code")
    ap.add_argument("--shares", type=int)
    ap.add_argument("--price", type=float)
    ap.add_argument("--kind", choices=["open", "close", "limit", "stop"], help="open/close = 寄付・引けの成行、limit = 指値、stop = 逆指値")
    ap.add_argument("--ref", type=float, help="指値・逆指値の注文の値段")
    ap.add_argument("--date", help="約定の日（省略時は今日）")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()

    if a.command == "daily":
        from .pipeline import run_daily
        run_daily(cfg, force=a.force, retrain=a.retrain, notify_on=not a.no_notify, collect=not a.no_collect)

    elif a.command == "train":
        from . import pool
        from .pipeline import dataset
        con = connect(cfg["data"]["db_path"])
        pl = pool.load(cfg)
        if pl is None:
            sys.exit("シグナル表がありません。先に daily を実行してください")
        learner.train(con, cfg, dataset(cfg, pl), pl["date"].max().strftime("%Y-%m-%d"))

    elif a.command == "fill":
        from . import fills
        if not (a.side and a.code and a.shares and a.price and a.kind):
            sys.exit("--side --code --shares --price --kind が必要です（指値・逆指値は --ref も）")
        print(fills.add(cfg, a.date or str(pd.Timestamp.today().date()), a.code, a.side, a.kind, a.shares, a.price, a.ref, a.note))
    elif a.command == "fills":
        from . import fills
        print(fills.report(cfg))

    elif a.command == "notify-test":
        sent = notify.send_text(cfg, "KabuScout テスト通知", "通知の設定は正常です ✅")
        print("送信:", sent or "なし（config.yaml / .env を確認）")

    elif a.command in ("research", "backtest", "research-ai"):  # research-ai = 日曜のAIの特徴量・専門モデルの研究
        from .pipeline import run_research
        run_research(cfg, research=a.command != "backtest", trials=a.trials, budget_min=a.budget_min,
                     notify_on=not a.no_notify, collect=not a.no_collect, part="ai" if a.command == "research-ai" else "main")

    elif a.command == "gates":  # 戦略検証ゲート: 既存の13本と本番のAIを、パラメータを変えずに通す（research/gates_existing.py）
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
        import gates_existing
        gates_existing.main(cfg)
    elif a.command == "gates-rerun":  # バグ修正の後のゲートのやり直し（台帳に kind=bugfix_rerun で書く。N に数えない）
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
        import gates_existing
        gates_existing.main(cfg, rerun=True)
    elif a.command == "gates-report":  # ゲートの判定の中身を読むだけ（試行台帳には書かない）
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
        import gates_report
        gates_report.main(cfg)
    elif a.command == "gates-g1-detail":  # 権利取りの打ち切りテストの食い違いの中身（読むだけ）
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
        import gates_g1_detail
        gates_g1_detail.main(cfg)
    elif a.command == "stop-seeds":  # 止める線の1段目に使う、複数の種の最悪の最大下落（§117。クラウドで約2時間）
        from .pipeline import run_stop_seeds
        run_stop_seeds(cfg, notify_on=not a.no_notify)

    elif a.command == "prices":  # 株価・配当・分割の取得だけ（分割の履歴を揃えるときなど、全期間の取り直しを毎日の実行とは別に済ませる）
        from .pipeline import store_of
        con = connect(cfg["data"]["db_path"])
        uni = data.refresh_universe(con, cfg)
        data.update_prices(store_of(cfg), uni["code"].tolist() + [cfg["universe"]["market_proxy"]], cfg)
    elif a.command == "tdnet":  # 適時開示の過去分の取得だけ（決算好反応の判定に必要。クラウドの初回の取得を早く済ませる）
        from . import tdnet
        tdnet.update(cfg, max_minutes=a.budget_min or 60)
    elif a.command == "jquants":
        from . import jquants
        if a.probe or not (cfg["data"]["db_path"].parent / "jquants" / "probe.json").exists():
            jquants.probe(cfg)
        print(jquants.update_fins(cfg, max_minutes=a.budget_min or 20))
    elif a.command == "evaluate-edinet":  # EDINET の財務データが効くかの確認（診断＋過去ペーパートレード）
        from . import evaluate
        from .edinet import FIN_FEATURES
        evaluate.run(cfg, "edinet", FIN_FEATURES, start_year=2012)
    elif a.command == "evaluate-jquants":
        from . import evaluate, jquants
        evaluate.run(cfg, "jquants", jquants.JQ_FEATURES, start_year=2024)
    elif a.command == "survivorship":
        from . import survivorship
        r = survivorship.collect(cfg, max_minutes=a.budget_min or 60)
        if r.get("fetched") and r["fetched"] >= r.get("delisted", 0):
            survivorship.analyze(cfg)
    elif a.command == "flows":  # 需給データ（信用残・空売り残高・品貸料）の取得だけ。空売り残高は約1年分のバックナンバーも
        from . import flows
        print(flows.collect(cfg))
    elif a.command == "tdnet-xbrl":  # 決算短信の数値（直近30日分の未取得）
        from . import tdnet_xbrl
        print(tdnet_xbrl.update(cfg, days=30, max_minutes=a.budget_min or 40))
    elif a.command == "tdnet-reasons":  # 業績予想の修正の理由を Claude で分類（直近30日分の未処理。Mac で .env の ANTHROPIC_API_KEY を使う）
        from . import tdnet_reasons
        print(tdnet_reasons.update(cfg, days=30, max_minutes=a.budget_min or 90))
    elif a.command == "evaluate-forecast":  # 自前の利益の予想（益回り）が効くかの確認
        from . import evaluate
        from .forecast import FC_FEATURES
        evaluate.run(cfg, "forecast", FC_FEATURES, start_year=2016)
    elif a.command == "edinet":
        from . import edinet
        print(edinet.update(cfg, max_minutes=a.budget_min or 30))
    elif a.command == "backup":
        from pathlib import Path
        from . import backup
        print(backup.push(cfg, Path(a.repo_dir)))
    elif a.command == "restore":
        from pathlib import Path
        from . import backup
        print(backup.restore(cfg, Path(a.src), force=a.force))
    elif a.command == "backup-drill":
        from pathlib import Path
        from . import backup
        v = backup.drill(Path(a.src))
        print(v)
        body = (f"{'✅ 戻せることを確認' if v['ok'] else '🔴 戻せない: ' + '; '.join(v['problems'][:5])}\n"
                f"写しの日時 {v['created_at']}・ファイル {v['files']}個・決済済みのペーパートレード {v.get('paper_closed')}件・"
                f"全候補の記録 {v.get('scored_files')}日分")
        if not a.no_notify:
            notify.send_text(cfg, "🧯 KabuScout バックアップの試し戻し", body)
        if not v["ok"]:
            sys.exit(1)
    elif a.command in ("shadow-due", "shadow-train"):
        import os
        from . import pool, revnet, shadow
        from .pipeline import dataset
        if a.command == "shadow-due":
            proxy = cfg["universe"]["market_proxy"]
            dates = data.PriceStore(cfg["data"]["price_dir"]).load(fields=["close"], codes=[proxy])["close"][proxy].dropna().index.to_series()
            keys = shadow.due(cfg, dates) + (["revnet"] if revnet.due(cfg, dates) else [])
        else:
            pl = pool.load(cfg)
            if pl is None:  # シグナル表の定義が変わった（例: 業績修正の過去分がそろった）日は、翌日の実行で作り直してから学習する
                keys = []
            else:
                ds = dataset(cfg, pl)
                dates = ds["date"].drop_duplicates()
                before = shadow.due(cfg, dates)
                shadow.ensure(cfg, ds, pl["date"].max().strftime("%Y-%m-%d"))
                keys = [k for k in before if k not in shadow.due(cfg, dates)]  # 学習できたもの
                if revnet.due(cfg, dates):  # 比較用の口座その3（修正好反応）のAI。失敗しても本番は止めない
                    try:
                        from .pipeline import params_path
                        from .strategies import load_params
                        revnet.train(cfg, pl, load_params(params_path(cfg)), pl["date"].max().strftime("%Y-%m-%d"))
                        keys.append("revnet")
                    except Exception as e:
                        print(f"修正好反応の比較用AIの学習に失敗（本番は続行）: {e}")
        print(f"{a.command}: {keys}")
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                f.write(f"{'due' if a.command == 'shadow-due' else 'trained'}={'true' if keys else 'false'}\n")
    elif a.command == "remind-push":
        from . import backup
        print(f"最後の push から {backup.remind_push(cfg)} 日")
    if a.command in ("jquants", "edinet", "evaluate-jquants", "survivorship", "tdnet", "train", "evaluate-edinet", "prices", "evaluate-forecast", "tdnet-xbrl", "flows"):  # データ取得だけの実行でも Webページの公開手順が失敗しないように
        from . import site
        site.build(connect(cfg["data"]["db_path"]), cfg)

    elif a.command == "site":
        from . import site
        print(site.build(connect(cfg["data"]["db_path"]), cfg))

    elif a.command == "status":
        con = connect(cfg["data"]["db_path"])
        q = lambda s: pd.read_sql(s, con)
        print(q("SELECT COUNT(DISTINCT code) AS 銘柄数, MIN(date) AS 開始, MAX(date) AS 最新, COUNT(*) AS 行数 FROM prices").to_string(index=False))
        print("\n[モデル]")
        print(q("SELECT version, data_end, n_train, active FROM models ORDER BY version DESC LIMIT 5").to_string(index=False))
        print("\n[通知した候補の答え合わせ（上位5件）]")
        print(q("SELECT COUNT(*) AS 件数, AVG(label) AS 勝率, AVG(ret) AS 平均リターン FROM signals WHERE labeled=1 AND rank<=5").to_string(index=False))
        print("\n[ペーパートレード]")
        print(paper.summary(con, cfg))
        print("\n[直近の実行]")
        print(q("SELECT * FROM runs ORDER BY data_date DESC LIMIT 5").to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
