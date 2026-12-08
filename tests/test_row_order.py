"""夜間 フェーズ4: 学習の行の並べ方（learner.order_rows）。§126: 同じ行でも並びが違うと別のモデルになっていた。"""
import numpy as np
import pandas as pd

from kabuscout import learner


def _toy(cfg, n_days=40, per_day=80, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-05", periods=n_days)
    n = n_days * per_day
    df = pd.DataFrame({f: rng.normal(size=n) for f in learner.model_features(cfg)})
    df["date"] = np.repeat(days, per_day)
    df["code"] = np.tile([str(1000 + k) for k in range(per_day)], n_days)
    df["ret_plan"] = 0.02 * df.iloc[:, 0] + rng.normal(scale=0.05, size=n)
    df["label"] = (df["ret_plan"] > 0).astype(int)
    return df


def _params():  # early stopping（検証用の行を random_state で選ぶ）を必ず使う
    return dict(learning_rate=0.1, max_iter=30, max_leaf_nodes=7, min_samples_leaf=50, early_stopping=True,
                validation_fraction=0.2, n_iter_no_change=3, random_state=42)


def _pred(cfg, tr, te):
    return learner.predict(learner.fit_models(tr, cfg, params=_params(), specialists_=[]), te)[1]


def test_default_is_stable_and_legacy_is_old_sort():
    d = pd.DataFrame(dict(date=pd.to_datetime(["2020-01-02", "2020-01-01", "2020-01-02"]), code=["b", "a", "a"], x=[1, 2, 3]))
    assert learner.ROW_ORDER == "stable"  # ユーザーの決定（2026-12-08）: (日付, 銘柄コード) 順で固定
    assert learner.order_rows(d).equals(learner.order_rows(d, "stable"))
    assert list(learner.order_rows(d)["code"]) == ["a", "a", "b"]
    assert learner.order_rows(d, "legacy").equals(d.sort_values("date").reset_index(drop=True))  # 以前の本番


def test_stable_ignores_input_order(cfg):
    df = _toy(cfg)
    a = learner.order_rows(df.sample(frac=1, random_state=1), "stable")
    b = learner.order_rows(df.sample(frac=1, random_state=2), "stable")
    pd.testing.assert_frame_equal(a, b)
    assert a["date"].is_monotonic_increasing


def test_shuffled_order_keeps_rows_and_dates():
    d = pd.DataFrame(dict(date=pd.to_datetime(["2020-01-02"] * 50 + ["2020-01-01"] * 50), code=[str(i) for i in range(100)], x=range(100)))
    s3, s3b, s4 = (learner.order_rows(d, k) for k in (3, 3, 4))
    pd.testing.assert_frame_equal(s3, s3b)  # 同じ番号なら同じ並び
    assert not s3["code"].equals(s4["code"])  # 番号が違えば並びが違う
    assert s3["date"].is_monotonic_increasing and sorted(s3["code"]) == sorted(d["code"])


def test_training_twice_and_from_any_input_order_is_identical(cfg):
    tr, te = _toy(cfg, seed=1), _toy(cfg, n_days=5, seed=2)
    p1 = _pred(cfg, learner.order_rows(tr.sample(frac=1, random_state=5), "stable"), te)
    p2 = _pred(cfg, learner.order_rows(tr.sample(frac=1, random_state=6), "stable"), te)
    p3 = _pred(cfg, learner.order_rows(tr.sample(frac=1, random_state=6), "stable"), te)
    assert np.array_equal(p1, p2) and np.array_equal(p2, p3)


def test_row_order_is_a_hidden_seed(cfg):
    """並べ方を固定しないと、同じ行・同じ種でも予測が変わる（§126 の再現。固定の意味の確かめ）。"""
    tr, te = _toy(cfg, seed=1), _toy(cfg, n_days=5, seed=2)
    a = _pred(cfg, learner.order_rows(tr, 1), te)
    b = _pred(cfg, learner.order_rows(tr, 2), te)
    assert not np.array_equal(a, b)


def test_default_equals_stable_on_many_ties_and_legacy_depends_on_input_order():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(dict(date=pd.to_datetime(rng.choice(pd.bdate_range("2020-01-01", periods=5), 2000)),
                          code=[str(i) for i in range(2000)], x=rng.normal(size=2000)))
    shuffled = d.sample(frac=1, random_state=3)
    assert learner.order_rows(shuffled).equals(learner.order_rows(d))  # 既定（stable）は入力の並びに左右されない
    assert not learner.order_rows(shuffled, "legacy")["code"].equals(learner.order_rows(d, "legacy")["code"])  # 以前の並びは左右される
