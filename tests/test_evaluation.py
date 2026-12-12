"""Checks that the metric code matches sklearn's reference implementations and that
pipelines are leak-free by construction. Run: .venv\\Scripts\\python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import classification_report, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from steel_defects import config as C, data, evaluation as E, features as F, models as M, validation as V  # noqa: E402


@pytest.fixture(scope="module")
def train():
    df = data.load_dataset()
    tr, _ = data.train_test_frames(df)
    return tr


def test_macro_f1_matches_classification_report():
    rng = np.random.default_rng(0)
    y = rng.choice(C.TARGETS, 300)
    p = np.where(rng.random(300) < 0.6, y, rng.choice(C.TARGETS, 300))
    rep = classification_report(y, p, labels=C.TARGETS, output_dict=True, zero_division=0)
    m = E.fold_metrics(y, p)
    assert m["macro_f1"] == pytest.approx(rep["macro avg"]["f1-score"])
    assert m["weighted_f1"] == pytest.approx(rep["weighted avg"]["f1-score"])
    assert m["accuracy"] == pytest.approx(rep["accuracy"])


def test_log_loss_uses_domain_column_order():
    # proba columns are in C.TARGETS order (not alphabetical): check against a manual computation
    rng = np.random.default_rng(2)
    y = np.array(C.TARGETS * 20)
    proba = rng.dirichlet(np.ones(7), len(y))
    manual = -np.mean(np.log(proba[np.arange(len(y)), [C.TARGETS.index(c) for c in y]]))
    m = E.fold_metrics(y, y, proba)
    assert m["log_loss"] == pytest.approx(manual)
    # perfect scores in domain order must give AUC = 1
    onehot = np.eye(7)[[C.TARGETS.index(c) for c in y]]
    assert E.fold_metrics(y, y, onehot * 0.9 + 0.1 / 7)["roc_auc_ovr_macro"] == pytest.approx(1.0)


def test_brier_and_ece_reference_values():
    y = np.array(C.TARGETS * 10)
    onehot = np.eye(7)[[C.TARGETS.index(c) for c in y]]
    assert E.multiclass_brier(y, onehot) == pytest.approx(0.0)
    assert E.multiclass_brier(y, np.full((len(y), 7), 1 / 7)) == pytest.approx(6 / 7)
    assert E.reliability(y, onehot)[1] == pytest.approx(0.0)          # confident and always right
    wrong = np.roll(onehot, 1, axis=1)
    assert E.reliability(y, wrong)[1] == pytest.approx(1.0)           # confident and always wrong


def test_one_se_rule_prefers_simpler():
    from steel_defects import tuning as T
    res = {"params": [{"clf__alpha": 0.01, "clf__l1_ratio": 0.0}, {"clf__alpha": 1.0, "clf__l1_ratio": 0.0}],
           "mean_test_score": [0.72, 0.715], "std_test_score": [0.03, 0.03]}
    r = T.one_se_choice(res, "logreg", 5)
    assert r.loc[r.is_best, "params"].iloc[0]["clf__alpha"] == 0.01
    assert r.loc[r.is_1se_simplest, "params"].iloc[0]["clf__alpha"] == 1.0


def test_missing_class_counts_as_zero_not_dropped():
    # a class absent from y_true AND y_pred must still be one of the 7 averaged labels
    y = np.array(["Bumps", "Pastry"] * 10)
    m = E.fold_metrics(y, y)
    assert m["macro_f1"] == pytest.approx(2 / 7)
    assert f1_score(y, y, average="macro") == pytest.approx(1.0)  # sklearn default would hide it


def test_corrected_ttest_is_more_conservative():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0.80, 0.02, 15), rng.normal(0.79, 0.02, 15)
    corr = E.corrected_paired_ttest(a, b, n_train=1241, n_val=311)
    plain_se = np.std(a - b, ddof=1) / np.sqrt(15)
    assert corr["corrected_se"] > plain_se


def test_split_is_fixed_and_disjoint(train):
    df = data.load_dataset()
    tr, te = data.train_test_frames(df)
    assert len(tr) == 1552 and len(te) == 389
    assert set(tr.index).isdisjoint(te.index)


@pytest.mark.parametrize("fs,n", [("full", 27), ("reduced", 23), ("reduced_eng", 25)])
def test_feature_set_sizes(train, fs, n):
    prep = F.build_preprocessor("tree", fs).fit(train[C.FEATURES])
    assert prep.transform(train[C.FEATURES]).shape[1] == n


def test_scaler_learns_only_from_training_fold(train):
    X, y = train[C.FEATURES], train[C.TARGET]
    tr, va = next(iter(V.primary_cv().split(X, y)))
    prep = F.build_preprocessor("linear", "reduced").fit(X.iloc[tr])
    scaler = prep.named_steps["transform"].named_transformers_["scale"]
    other = [c for c in F.FEATURE_SETS["reduced"] if c not in F.LOG_FEATURES + F.BINARY]
    np.testing.assert_allclose(scaler.mean_, X.iloc[tr][other].mean().values)


def test_predict_equals_argmax_proba(train):
    X, y = train[C.FEATURES], train[C.TARGET].astype(str)
    for name in M.MODELS:
        pipe = M.make_pipeline(name, "reduced", "balanced").fit(X.iloc[:600], y.iloc[:600])
        proba = pipe.predict_proba(X.iloc[600:800])
        assert (pipe.classes_[proba.argmax(1)] == pipe.predict(X.iloc[600:800])).all()
