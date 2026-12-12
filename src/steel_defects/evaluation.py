"""Cross-validation runner and multiclass metrics.

Every configuration is evaluated on the *same* list of (train_idx, val_idx) splits, so
scores are paired fold-by-fold. Out-of-fold (OOF) predictions are kept per repeat so
that per-class metrics can be computed on pooled predictions (each training row is
predicted exactly once per repeat), which is stable even for classes with ~10 rows
per fold.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, f1_score, log_loss, precision_recall_fscore_support,
                             precision_score, recall_score, roc_auc_score)

from . import config as C

LABELS = list(C.TARGETS)


def fold_metrics(y_true, y_pred, proba=None) -> dict:
    """Aggregate metrics for one validation fold. All averages are over the 7 fixed labels."""
    m = {
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0),
    }
    if proba is not None:
        # proba columns follow LABELS (domain order); sklearn's log_loss / roc_auc_score
        # require columns in *sorted* label order, so reorder explicitly.
        order = np.argsort(LABELS)
        lab_sorted, p_sorted = list(np.array(LABELS)[order]), np.asarray(proba)[:, order]
        present = np.isin(LABELS, np.unique(y_true))
        m["log_loss"] = log_loss(y_true, p_sorted, labels=lab_sorted)
        m["roc_auc_ovr_macro"] = (roc_auc_score(y_true, p_sorted, labels=lab_sorted, multi_class="ovr",
                                                average="macro") if present.all() else np.nan)
        m["brier"] = multiclass_brier(y_true, proba)
        m["ece_top_label"] = reliability(y_true, proba)[1]
    return m


def multiclass_brier(y_true, proba) -> float:
    """Mean over rows of sum_k (p_k - 1[y=k])^2, columns in LABELS order. Range [0, 2]."""
    onehot = (np.asarray(y_true)[:, None] == np.array(LABELS)[None, :]).astype(float)
    return float(np.mean(np.sum((np.asarray(proba) - onehot) ** 2, axis=1)))


def reliability(y_true, proba, n_bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Top-label reliability table and expected calibration error (equal-width bins)."""
    proba = np.asarray(proba)
    conf = proba.max(axis=1)
    correct = (np.array(LABELS)[proba.argmax(axis=1)] == np.asarray(y_true)).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    t = (pd.DataFrame({"bin": bins, "conf": conf, "acc": correct})
         .groupby("bin").agg(confidence=("conf", "mean"), accuracy=("acc", "mean"), n=("acc", "size")))
    ece = float((t["n"] * (t["confidence"] - t["accuracy"]).abs()).sum() / len(conf))
    return t.reset_index(), ece


def probability_metrics(y_true, proba) -> dict:
    order = np.argsort(LABELS)
    _, ece = reliability(y_true, proba)
    return {"log_loss": log_loss(y_true, np.asarray(proba)[:, order], labels=list(np.array(LABELS)[order])),
            "brier": multiclass_brier(y_true, proba), "ece_top_label": ece}


def per_class_table(y_true, y_pred) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s}, index=pd.Index(LABELS, name="class"))


def complexity(est) -> float:
    """Model size: non-zero coefficients (LR), total tree nodes (RF), total leaves (LightGBM)."""
    name = type(est).__name__
    if name == "LogisticRegression":
        return float(np.count_nonzero(est.coef_) + est.intercept_.size)
    if name == "RandomForestClassifier":
        return float(sum(t.tree_.node_count for t in est.estimators_))
    if name == "LGBMClassifier":
        return float(sum(t["num_leaves"] for t in est.booster_.dump_model()["tree_info"]))
    return np.nan


def _final_estimator(model):
    est = model[-1] if hasattr(model, "steps") else model
    if type(est).__name__ == "CalibratedClassifierCV":
        inner = est.calibrated_classifiers_[0].estimator
        est = inner[-1] if hasattr(inner, "steps") else inner
    return est


def _fit_one(pipe, X, y_arr, i, tr, va, n_splits, config):
    model = clone(pipe)
    t0 = time.perf_counter()
    model.fit(X.iloc[tr], y_arr[tr])
    fit_s = time.perf_counter() - t0
    proba = model.predict_proba(X.iloc[va])
    proba = pd.DataFrame(proba, columns=list(model.classes_)).reindex(columns=LABELS, fill_value=0.0).values
    pred = np.asarray(model.predict(X.iloc[va])).astype(str)  # the model's own decision rule
    rep, fold = divmod(i, n_splits)
    row = {**config, "repeat": rep, "fold": fold, "fit_seconds": fit_s,
           "complexity": complexity(_final_estimator(model)), **fold_metrics(y_arr[va], pred, proba)}
    oof = pd.DataFrame({"row_id": X.index[va], "repeat": rep, "y_true": y_arr[va], "y_pred": pred,
                        **{f"p_{c}": proba[:, j] for j, c in enumerate(LABELS)}}).assign(**config)
    return row, oof


def run_cv(pipe, X: pd.DataFrame, y: pd.Series, splits, n_splits: int, config: dict, n_jobs: int = 1):
    """Fit a fresh clone per split. Returns (fold_scores_df, oof_df).

    splits: list of (train_idx, val_idx); consecutive blocks of `n_splits` form one repeat.
    n_jobs > 1 runs folds in parallel (give the estimator n_jobs=1 then).
    """
    from joblib import Parallel, delayed

    y_arr = np.asarray(y).astype(str)
    out = Parallel(n_jobs=n_jobs)(delayed(_fit_one)(pipe, X, y_arr, i, tr, va, n_splits, config)
                                  for i, (tr, va) in enumerate(splits))
    return pd.DataFrame([r for r, _ in out]), pd.concat([o for _, o in out], ignore_index=True)


def pooled_per_class(oof: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Per-class P/R/F1/support on pooled OOF predictions, averaged over repeats (support = rows per repeat)."""
    out = []
    for keys, g in oof.groupby(by + ["repeat"], sort=False):
        t = per_class_table(g.y_true, g.y_pred).reset_index()
        for k, v in zip(by + ["repeat"], keys if isinstance(keys, tuple) else (keys,)):
            t[k] = v
        out.append(t)
    t = pd.concat(out)
    agg = t.groupby(by + ["class"], sort=False)[["precision", "recall", "f1", "support"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def pooled_macro_f1(oof: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Macro-F1 on pooled OOF predictions per repeat (used for grouped CV)."""
    r = (oof.groupby(by + ["repeat"], sort=False)
         .apply(lambda g: f1_score(g.y_true, g.y_pred, labels=LABELS, average="macro", zero_division=0))
         .rename("pooled_macro_f1").reset_index())
    return r


def corrected_paired_ttest(a: np.ndarray, b: np.ndarray, n_train: int, n_val: int) -> dict:
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated k-fold CV.

    The plain paired t-test is over-confident because CV training sets overlap;
    the correction inflates the variance by (1/J + n_val/n_train).
    """
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = d.var(ddof=1)
    se = np.sqrt((1 / J + n_val / n_train) * var)
    t = d.mean() / se if se > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return {"mean_diff": d.mean(), "corrected_se": se, "t": t, "p_value": p}
