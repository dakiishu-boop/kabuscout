"""学び直しの決まり（§146、大樹の決定 2026-12-18）:
対決をやめて毎回 final を採用する／歯止め（未知期間の AUC の線と明らかな壊れ）／試した日から数える／朝の予備では学び直さない。
重い学習は差し替える（fit_models・predict を作り物にして、train の流れだけを確かめる）。"""
import inspect
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import pytest

from kabuscout import learner, notify, pipeline
from kabuscout.db import connect

FEATS = ["f1", "f2"]


def _ds(n_days=400, n_codes=12, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=n_days)
    d = pd.DataFrame([(t, f"{1000 + c}") for t in days for c in range(n_codes)], columns=["date", "code"])
    d["label"] = rng.integers(0, 2, len(d))
    d["ret"] = rng.normal(0, 0.02, len(d)) + 0.01 * d["label"]
    d["f1"], d["f2"] = rng.normal(size=len(d)), rng.normal(size=len(d))
    d["complete"] = True
    return d


@pytest.fixture
def env(cfg, monkeypatch):
    """作り物の学習: models["q"] が "good" なら正解に近い予測、"bad" なら当てずっぽうより悪い、"nan"・"flat" は壊れ。"""
    monkeypatch.setattr(learner, "model_features", lambda cfg: list(FEATS))
    monkeypatch.setattr(learner, "with_plan_outcomes",
                        lambda d, cfg, store=None: d.assign(ret_plan=d["ret"], complete_plan=True))
    plan = {"q": "good"}

    def fit(tr, cfg, params=None, features=None, seeds=1, specialists_=None):
        return dict(q=plan["q"], features=list(FEATS), win=None, n=len(tr))

    def predict(models, df):
        rng = np.random.default_rng(len(df))
        q = models["q"]
        if q == "good":
            p = 0.3 + 0.4 * df["label"].to_numpy() + rng.normal(0, 0.05, len(df))
        elif q == "bad":  # 当てずっぽうより少し悪い（AUC ≈ 0.4）
            p = rng.random(len(df)) - 0.2 * df["label"].to_numpy()
        elif q == "nan":
            p = np.full(len(df), np.nan)
        else:  # flat
            p = np.full(len(df), 0.4)
        return p, p

    class PI:
        importances_mean = np.zeros(len(FEATS))

    monkeypatch.setattr(learner, "fit_models", fit)
    monkeypatch.setattr(learner, "predict", predict)
    monkeypatch.setattr(learner, "permutation_importance", lambda *a, **k: PI())
    monkeypatch.setattr(learner, "_record_stats", lambda *a, **k: None)
    sent = []
    monkeypatch.setattr(notify, "send_text", lambda cfg, title, body: sent.append((title, body)))
    con = connect(cfg["data"]["db_path"])
    return dict(cfg=cfg, con=con, plan=plan, sent=sent)


def _champion(env, data_end="2021-06-01", feats=FEATS):
    """強い現役（完璧に当てる作り物）を active=1 で置く。"""
    cfg, con = env["cfg"], env["con"]
    path = cfg["data"]["model_dir"] / "model_champ.joblib"
    b = dict(models=dict(q="good", features=list(feats)), features=list(feats), version="champ", alpha=1.0,
             metrics=dict(auc=0.99, daily_top_ret=0.05, base_ret=0.0), data_end=data_end)
    joblib.dump(b, path)
    con.execute("INSERT INTO models VALUES (?,?,?,?,?,?,?,1)", ("champ", "2021-06-01T00:00:00", data_end, 1, "{}",
                                                                "{}", str(path)))
    con.commit()


def _active(con):
    return con.execute("SELECT version FROM models WHERE active=1").fetchall()


def test_final_is_adopted_every_time_even_against_a_strong_champion(env):
    _champion(env)
    b = learner.train(env["con"], env["cfg"], _ds(), "2021-07-01")
    assert b["version"] != "champ" and b["metrics"]["verdict"] == "毎回採用（対決なし）"
    assert [r[0] for r in _active(env["con"])] == [b["version"]]
    assert b["models"]["n"] == len(_ds())          # 採用されたのは全データで学んだ final
    assert learner.LAST_OUTCOME["adopted"] is True


def test_guard_keeps_champion_records_try_and_notifies(env):
    _champion(env)
    env["plan"]["q"] = "bad"                        # 未知期間の AUC ≈ 0.5 < 仮の線 0.52
    b = pipeline._train(env["con"], env["cfg"], _ds(), "2021-07-01", notify_on=True)
    assert b["version"] == "champ"
    assert [r[0] for r in _active(env["con"])] == ["champ"]
    rej = env["con"].execute("SELECT version, data_end, active, metrics FROM models WHERE version LIKE '%-rejected'").fetchall()
    assert len(rej) == 1 and rej[0][1] == "2021-07-01" and rej[0][2] == 0 and "歯止めで不採用" in rej[0][3]
    assert learner.last_tried(env["con"]) == "2021-07-01"
    assert env["sent"] and env["sent"][0][0].startswith("⚠️ KabuScout 歯止め")
    assert "AUC" in env["sent"][0][1]


@pytest.mark.parametrize("q, word", [("nan", "NaN"), ("flat", "すべて同じ値")])
def test_obvious_breakage_is_never_adopted_whatever_the_line(env, q, word):
    _champion(env)
    env["cfg"]["learning"]["min_holdout_auc"] = 0.0   # 線を一番ゆるくしても
    env["plan"]["q"] = q
    b = learner.train(env["con"], env["cfg"], _ds(), "2021-07-01")
    assert b["version"] == "champ" and word in learner.LAST_OUTCOME["reason"]


def test_feature_count_mismatch_is_breakage(env, monkeypatch):
    _champion(env)
    monkeypatch.setattr(learner, "model_features", lambda cfg: FEATS + ["f3"])
    m = dict(q="good", features=list(FEATS))
    assert "特徴量の数" in learner.broken_reason(m, _ds(50).assign(f3=0.0), env["cfg"])


def test_after_a_guard_rejection_next_day_does_not_retrain_but_five_days_later_does():
    days = pd.bdate_range("2021-06-25", "2021-07-20")
    evening = lambda d: datetime(*map(int, d.split("-")), 17, 0)
    # 7/1 に試して歯止めで不採用 → last_tried は 7/1（現役の data_end は 6/01 のまま）
    for d, want in (("2021-07-02", False), ("2021-07-07", False), ("2021-07-08", True)):
        do, why = pipeline.retrain_decision(True, "2021-07-01", days[days <= d], d, 5, now=evening(d))
        assert do is want and why == ""


def test_morning_backup_run_skips_retrain_and_next_evening_retrains():
    days = pd.bdate_range("2021-06-25", "2021-07-20")
    d = "2021-07-08"                                  # 7/1 から5営業日＝学び直しの日
    upto = days[days <= d]
    do, why = pipeline.retrain_decision(True, "2021-07-01", upto, d, 5, now=datetime(2021, 7, 9, 8, 17))
    assert do is False and "朝の予備" in why and "次の起動" in why
    nxt = "2021-07-09"                                # その日の夕方の起動（学び直していないので数えは続く）
    do, why = pipeline.retrain_decision(True, "2021-07-01", days[days <= nxt], nxt, 5, now=datetime(2021, 7, 9, 16, 47))
    assert do is True and why == ""
    # モデルが無い・--retrain のときは朝でも学ぶ
    assert pipeline.retrain_decision(False, None, upto, d, 5, now=datetime(2021, 7, 9, 8, 17))[0] is True
    assert pipeline.retrain_decision(True, "2021-07-01", upto, d, 5, forced=True, now=datetime(2021, 7, 9, 8, 17))[0] is True


def test_weekend_research_still_always_retrains():
    """週末の研究（run_research・_research_ai）は retrain_decision を通らず、_train を直接呼ぶ（今までどおり必ず学び直す）。"""
    src = inspect.getsource(pipeline.run_research) + inspect.getsource(pipeline._research_ai)
    assert "_train(con, cfg, ds" in src and "retrain_decision" not in src
    assert "learner.train(" not in src                # 歯止めの通知を通らない呼び方が残っていない


def test_research_retrain_adopts_even_with_recent_try(env):
    """試した日の数え方は daily だけのもの。train そのものは、直前に試していても採用する（土曜の研究の学び直し）。"""
    _champion(env, data_end="2021-07-01")
    b = learner.train(env["con"], env["cfg"], _ds(), "2021-07-01")
    assert b["version"] != "champ" and learner.LAST_OUTCOME["adopted"] is True


def test_feature_change_day_with_guard_line_adopts_with_warning(env):
    """特徴量の構成が変わった日は、歯止めの線に当たっても古い特徴量の現役を残さない（初回と同じ扱い: 採用して警告）。"""
    _champion(env, feats=["f1"])                      # 現役は古い特徴量（f1 だけ）
    env["plan"]["q"] = "bad"
    b = pipeline._train(env["con"], env["cfg"], _ds(), "2021-07-01", notify_on=True)
    assert b["version"] != "champ"
    assert [r[0] for r in _active(env["con"])] == [b["version"]]
    assert b["metrics"]["verdict"].startswith("特徴量の構成が変わったため最新データで更新")
    assert learner.LAST_OUTCOME["adopted"] is True and learner.LAST_OUTCOME["warning"]
    assert env["sent"] and env["sent"][0][0].startswith("⚠️ KabuScout 歯止めに当たったが新しいモデルを採用")


@pytest.mark.parametrize("q", ["nan", "flat"])
def test_feature_change_day_with_breakage_uses_no_model(env, q):
    """大樹の決定 2026-12-19 の (C): 特徴量が変わった日（または初回）に明らかな壊れ → そのモデルを使わない。
    古い特徴量の現役も使わない（active は変えない）。壊れの試しは「試した日」に数えない。"""
    _champion(env, data_end="2021-06-01", feats=["f1"])
    env["plan"]["q"] = q
    b = pipeline._train(env["con"], env["cfg"], _ds(), "2021-07-01", notify_on=True)
    assert b is None
    assert learner.LAST_OUTCOME["unusable"] is True and learner.LAST_OUTCOME["adopted"] is False
    rej = env["con"].execute("SELECT active, metrics FROM models WHERE version LIKE '%-rejected'").fetchall()
    assert len(rej) == 1 and rej[0][0] == 0 and "壊れで不採用" in rej[0][1]
    assert learner.broken_streak(env["con"]) == 1
    assert learner.last_tried(env["con"]) == "2021-06-01"   # 壊れの試しは数えない
    bundle = learner.load_active(env["con"], env["cfg"])    # 残っているのは古い特徴量の現役だけ
    assert not learner.usable(bundle, env["cfg"])
    nm = pipeline.no_model_outcome(learner.usable(bundle, env["cfg"]), learner.broken_streak(env["con"]), False, None)
    assert nm["status"] == "no_model" and nm["notify"] and "新規の買いを見送りました" in nm["note"]
    assert not nm["note"].startswith("⛔ 人の手で直す必要あり")


def test_initial_day_with_breakage_uses_no_model(env):
    env["plan"]["q"] = "nan"
    assert learner.train(env["con"], env["cfg"], _ds(), "2021-07-01") is None
    assert learner.LAST_OUTCOME["unusable"] is True and _active(env["con"]) == []


def test_broken_day_has_no_new_buys_but_exits_still_run(cfg):
    """壊れの日（使えるモデルが無い）: ^N225 が欠けた日と同じ仕組みで、新規の注文は 0、保有の損切りは動く。"""
    from kabuscout import db, paper
    from tests.test_proxy_missing import CODE, _pick, _stop_days, idx
    con = db.connect(cfg["data"]["db_path"])
    cfg["labeling"]["stop_mode"] = "intraday"
    con.execute("INSERT INTO paper_positions(signal_date,code,name,atr,tp_atr,sl_atr,horizon,capital,status) "
                "VALUES (?,?,'テスト',30.0,2.0,1.0,10,1000000,'pending')", (idx[0].strftime("%Y-%m-%d"), CODE))
    con.execute("INSERT INTO signals(date,code,close) VALUES (?,?,?)", (idx[0].strftime("%Y-%m-%d"), CODE, 1500.0))
    con.commit()
    nm = pipeline.no_model_outcome(False, 1, False, None)
    po = dict(buy=False, status=nm["status"], notify=nm["notify"], note=nm["note"])  # run_daily と同じ上書き
    for i in range(0, 6):
        ind = {k: v.iloc[: i + 1] for k, v in _stop_days(i).items()}
        ind["mkt_dev75"] = ind["close"] * 0 + 0.01
        ind["mkt_ret20"] = ind["mkt_dev75"]
        top = _pick() if i == 5 else _pick().iloc[0:0]
        buy = top if po["buy"] else top.iloc[0:0]
        paper.step(con, cfg, ind, buy, idx[i])
    pos = pd.read_sql("SELECT * FROM paper_positions ORDER BY id", con)
    held = pos[pos["code"] == CODE].iloc[0]
    assert (held["status"], held["reason"]) == ("closed", "損切")  # 損切りは動く
    assert len(pos[pos["signal_date"] == idx[5].strftime("%Y-%m-%d")]) == 0  # 新規の注文なし
    src = inspect.getsource(pipeline.run_daily)                   # run_daily が壊れの日に買いを止め、古いモデルで点を付けない
    assert "nm = no_model_outcome(learner.usable(bundle, cfg)" in src
    assert "po = dict(buy=False, status=nm[\"status\"]" in src and "bundle = None" in src


def _final_q(env, monkeypatch, q_final):
    """未知期間のモデル（purge_end まで）は plan["q"]、全データの final だけ q_final にする。"""
    fit0 = learner.fit_models
    n_all = len(_ds())

    def fit(tr, cfg, **k):
        m = fit0(tr, cfg, **k)
        return dict(m, q=q_final) if len(tr) == n_all else m
    monkeypatch.setattr(learner, "fit_models", fit)


@pytest.mark.parametrize("q_final", ["nan", "flat"])
def test_feature_change_day_guard_line_and_broken_final_uses_no_model(env, monkeypatch, q_final):
    """穴の修正（2026-12-19）: 現役を残せない日に線に当たっても、final の壊れの検査を飛ばさない。
    壊れていれば (C) の道: None を返し、壊れの不採用の行を残し、その日の新規の注文は0（損切りは動く）。"""
    _champion(env, data_end="2021-06-01", feats=["f1"])
    env["plan"]["q"] = "bad"                                   # 未知期間は線（AUC 0.52）に当たる
    _final_q(env, monkeypatch, q_final)                        # final は壊れている
    b = pipeline._train(env["con"], env["cfg"], _ds(), "2021-07-01", notify_on=True)
    assert b is None
    out = learner.LAST_OUTCOME
    assert out["unusable"] is True and out["broken"] is True and out["adopted"] is False
    assert "（線:" in out["reason"] and "AUC" in out["reason"]
    rej = env["con"].execute("SELECT active, metrics FROM models WHERE version LIKE '%-rejected'").fetchall()
    assert len(rej) == 1 and rej[0][0] == 0 and '"broken": true' in rej[0][1] and "壊れで不採用" in rej[0][1]
    assert [r[0] for r in _active(env["con"])] == ["champ"]   # 新しいモデルは active にならない
    assert learner.broken_streak(env["con"]) == 1 and learner.last_tried(env["con"]) == "2021-06-01"
    nm = pipeline.no_model_outcome(learner.usable(learner.load_active(env["con"], env["cfg"]), env["cfg"]),
                                   learner.broken_streak(env["con"]), False, None)
    assert nm is not None
    test_broken_day_has_no_new_buys_but_exits_still_run(env["cfg"])   # その日の新規の注文は0、保有の損切りは動く


def test_feature_change_day_guard_line_and_healthy_final_still_adopts(env, monkeypatch):
    """線に当たったが final は正常: 今までどおり警告して採用する。"""
    _champion(env, feats=["f1"])
    env["plan"]["q"] = "bad"
    _final_q(env, monkeypatch, "good")
    b = pipeline._train(env["con"], env["cfg"], _ds(), "2021-07-01", notify_on=True)
    assert b is not None and b["version"] != "champ" and learner.LAST_OUTCOME["warning"]
    assert [r[0] for r in _active(env["con"])] == [b["version"]]


def test_champion_day_guard_line_does_not_build_final(env, monkeypatch):
    """現役がある日に線に当たったら、今までどおり final を作らず、現役を残し、試した日から数える。"""
    _champion(env)
    env["plan"]["q"] = "bad"
    calls = []
    fit0 = learner.fit_models
    monkeypatch.setattr(learner, "fit_models", lambda tr, cfg, **k: calls.append(len(tr)) or fit0(tr, cfg, **k))
    b = learner.train(env["con"], env["cfg"], _ds(), "2021-07-01")
    assert b["version"] == "champ" and len(calls) == 1 and calls[0] < len(_ds())
    assert learner.LAST_OUTCOME["broken"] is False and learner.last_tried(env["con"]) == "2021-07-01"


def test_broken_holdout_model_with_no_champion_skips_final(env, monkeypatch):
    """任意の項目: 未知期間のモデルがすでに壊れていて残せる現役も無い日は、final を作らない（時間を省く）。"""
    env["plan"]["q"] = "nan"
    calls = []
    fit0 = learner.fit_models
    monkeypatch.setattr(learner, "fit_models", lambda tr, cfg, **k: calls.append(len(tr)) or fit0(tr, cfg, **k))
    assert learner.train(env["con"], env["cfg"], _ds(), "2021-07-01") is None
    assert len(calls) == 1 and learner.LAST_OUTCOME["unusable"] is True


def test_usable_model_means_no_skip():
    assert pipeline.no_model_outcome(True, 3, False, None) is None
    assert pipeline.no_model_outcome(False, 0, False, None) is None  # 壊れていない（モデルが無いだけ）ときは今までどおり


def test_next_run_retrains_right_after_breakage(env):
    """壊れで採用しなかったときだけ、試した日から数えず次の起動ですぐ学び直す（朝の予備の規則はそのまま）。"""
    _champion(env, data_end="2021-06-28")
    env["plan"]["q"] = "nan"
    b = learner.train(env["con"], env["cfg"], _ds(), "2021-07-01")   # 壊れ → 現役を残す
    assert b["version"] == "champ" and learner.LAST_OUTCOME["broken"] is True
    con = env["con"]
    days = pd.bdate_range("2021-06-25", "2021-07-20")
    d = "2021-07-02"                                                   # 翌営業日の夕方の起動
    lt = None if learner.broken_streak(con) > 0 else learner.last_tried(con)   # run_daily と同じ渡し方
    assert pipeline.retrain_decision(True, lt, days[days <= d], d, 5, now=datetime(2021, 7, 2, 16, 47)) == (True, "")
    do, why = pipeline.retrain_decision(True, lt, days[days <= d], d, 5, now=datetime(2021, 7, 3, 8, 17))
    assert do is False and "壊れていた" in why                        # 朝の予備では学び直さない
    assert "None if learner.broken_streak(con) > 0 else learner.last_tried(con)" in inspect.getsource(pipeline.run_daily)
    # 線に当たった不採用（壊れではない）は今までどおり、試した日から数える
    env["plan"]["q"] = "bad"
    learner.train(con, env["cfg"], _ds(), "2021-07-02")
    assert learner.broken_streak(con) == 0 and learner.last_tried(con) == "2021-07-02"


def test_two_breakages_in_a_row_ask_for_a_human(env, monkeypatch):
    """2回続けて壊れたら見送りを続け、通知の先頭に「人の手で直す必要あり」。"""
    import time
    env["plan"]["q"] = "nan"
    learner.train(env["con"], env["cfg"], _ds(), "2021-07-01")
    time.sleep(1.1)                                                    # trained_at を秒で分ける
    monkeypatch.setattr(learner, "datetime", _Later)
    learner.train(env["con"], env["cfg"], _ds(), "2021-07-02")
    assert learner.broken_streak(env["con"]) == 2
    nm = pipeline.no_model_outcome(False, 2, False, "no_model")
    assert nm["note"].startswith("⛔ 人の手で直す必要あり") and nm["notify"]
    assert pipeline.no_model_outcome(False, 2, True, "no_model")["status"] == "ok"   # 最後の機会では「処理済み」として終える
    # 現役が残っているときの壊れ（2回目）も、通知の先頭に出す
    _champion(env)
    learner.train(env["con"], env["cfg"], _ds(), "2021-07-05")
    env["sent"].clear()
    pipeline._train(env["con"], env["cfg"], _ds(), "2021-07-06", notify_on=True)
    assert env["sent"] and env["sent"][0][1].startswith("⛔ 人の手で直す必要あり")


class _Later(datetime):
    """rejected の version（分の単位）が重ならないように、学んだ時刻を1分ずつ進める。"""
    _n = 0

    @classmethod
    def now(cls, tz=None):
        cls._n += 1
        return datetime.now(tz) + pd.Timedelta(minutes=cls._n)


def test_feature_change_without_guard_is_adopted_quietly(env):
    _champion(env, feats=["f1"])
    b = pipeline._train(env["con"], env["cfg"], _ds(), "2021-07-01", notify_on=True)
    assert b["metrics"]["verdict"] == "特徴量の構成が変わったため最新データで更新"
    assert not learner.LAST_OUTCOME.get("warning") and env["sent"] == []
