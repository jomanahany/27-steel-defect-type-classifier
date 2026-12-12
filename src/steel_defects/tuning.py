"""Search spaces, capacity proxies and the one-standard-error selection rule (Phase 5).

Search spaces are deliberately small and centred on regularisation, because Phase 4
showed default LightGBM (~21k leaves) and RF (~35-44k nodes) are heavily
over-parameterised for ~1,240 training rows per fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

P = "clf__"  # parameters live on the Pipeline's final step

SPACES = {
    "lgbm": {
        P + "num_leaves": [4, 8, 16, 31],
        P + "max_depth": [-1, 3, 5, 8],
        P + "min_child_samples": [5, 10, 20, 40],
        P + "learning_rate": [0.03, 0.05, 0.1],
        P + "n_estimators": [100, 200, 400, 800],
        P + "reg_lambda": [0.0, 1.0, 5.0, 20.0],
        P + "colsample_bytree": [0.5, 0.8, 1.0],
        P + "subsample": [0.7, 1.0],
    },
    "rf": {
        P + "n_estimators": [300, 600, 1000],
        P + "max_features": ["sqrt", 0.33, 0.5, 0.75, 1.0],
        P + "min_samples_leaf": [1, 2, 3, 5, 8],
        P + "max_depth": [None, 8, 12, 20],
        P + "class_weight": ["balanced", "balanced_subsample"],
    },
    "logreg": {
        P + "alpha": [float(a) for a in np.round(np.logspace(-3, 2, 11), 5)],  # alpha = 1/C: C 1000 -> 0.01
        P + "l1_ratio": [0.0, 0.5, 1.0],
    },
}
N_ITER = {"lgbm": 60, "rf": 40, "logreg": None}  # None = full grid (33 points)
FIXED = {"lgbm": {"subsample_freq": 1}, "rf": {}, "logreg": {}}


def capacity(model: str, params: dict, n_train: int = 1241) -> float:
    """Nominal capacity used to break ties in favour of simpler models (higher = more complex).

    lgbm: boosting rounds x max leaves per tree (bounded by depth) -> total leaves upper bound
    rf:   leaves per tree upper bound (n_train / min_samples_leaf, bounded by 2^depth); more
          trees do not add variance, so n_estimators is not counted
    logreg: 1 / alpha (weaker penalty = more effective freedom); L1 share lowers it slightly
    """
    g = lambda k: params[P + k]
    if model == "lgbm":
        leaves = g("num_leaves") if g("max_depth") in (-1, None) else min(g("num_leaves"), 2 ** g("max_depth"))
        return float(g("n_estimators") * leaves)
    if model == "rf":
        leaves = n_train / g("min_samples_leaf")
        if g("max_depth") is not None:
            leaves = min(leaves, 2 ** g("max_depth"))
        return float(leaves)
    if model == "logreg":
        return float(1.0 / g("alpha") * (1 - 0.5 * g("l1_ratio")))
    raise ValueError(model)


def one_se_choice(cv_results: dict, model: str, n_splits: int) -> pd.DataFrame:
    """Rank candidates; flag the best and the simplest within one standard error of the best."""
    r = pd.DataFrame(cv_results)
    r["params"] = r["params"].apply(dict)
    r["se"] = r["std_test_score"] / np.sqrt(n_splits)
    r["capacity"] = r["params"].apply(lambda p: capacity(model, p))
    best = r.loc[r["mean_test_score"].idxmax()]
    r["within_1se"] = r["mean_test_score"] >= best["mean_test_score"] - best["se"]
    r["is_best"] = r.index == best.name
    simple_idx = r[r["within_1se"]].sort_values(["capacity", "mean_test_score"], ascending=[True, False]).index[0]
    r["is_1se_simplest"] = r.index == simple_idx
    if "mean_train_score" in r:
        r["train_minus_val"] = r["mean_train_score"] - r["mean_test_score"]
    return r.sort_values("mean_test_score", ascending=False)


def strip(params: dict) -> dict:
    return {k.removeprefix(P): v for k, v in params.items()}
