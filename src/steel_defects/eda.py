"""Reusable, side-effect-free data-quality and EDA computations (tables only; plots live in plotting.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------- inspection
def schema_table(df: pd.DataFrame) -> pd.DataFrame:
    """dtype, missing, unique counts and range for every column."""
    num = df.select_dtypes("number")
    out = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "n_missing": df.isna().sum(),
        "n_unique": df.nunique(),
    })
    out["min"] = num.min()
    out["max"] = num.max()
    out["all_integer_valued"] = num.apply(lambda s: bool(np.all(np.mod(s.dropna(), 1) == 0)))
    return out


def duplicate_report(df: pd.DataFrame, features: list[str] = C.FEATURES) -> dict:
    """Exact duplicate rows, and feature-identical rows (with/without conflicting labels)."""
    full_dups = int(df.duplicated().sum())
    feat_dup_mask = df.duplicated(subset=features, keep=False)
    conflicting = 0
    if feat_dup_mask.any() and C.TARGET in df:
        conflicting = int(
            df[feat_dup_mask].groupby(features, observed=True)[C.TARGET].nunique().gt(1).sum()
        )
    return {
        "exact_duplicate_rows": full_dups,
        "rows_in_feature_duplicate_groups": int(feat_dup_mask.sum()),
        "feature_groups_with_conflicting_labels": conflicting,
    }


def validity_checks(raw: pd.DataFrame) -> pd.DataFrame:
    """Domain-logic checks on the raw frame. Each row: check, n_violations, rule."""
    eps = 1e-6
    checks = {
        "one fault label per row": (raw[C.TARGETS].sum(axis=1) != 1, "sum of 7 fault flags == 1"),
        "one steel type per row": (
            raw["TypeOfSteel_A300"] + raw["TypeOfSteel_A400"] != 1, "A300 + A400 == 1"),
        "X_Minimum <= X_Maximum": (raw["X_Minimum"] > raw["X_Maximum"], "bounding box ordered"),
        "Y_Minimum <= Y_Maximum": (raw["Y_Minimum"] > raw["Y_Maximum"], "bounding box ordered"),
        "Min lum <= Max lum": (
            raw["Minimum_of_Luminosity"] > raw["Maximum_of_Luminosity"], "luminosity ordered"),
        "Pixels_Areas > 0": (raw["Pixels_Areas"] <= 0, "defect has area"),
        "Perimeters > 0": ((raw["X_Perimeter"] <= 0) | (raw["Y_Perimeter"] <= 0), "defect has extent"),
        "Thickness > 0": (raw["Steel_Plate_Thickness"] <= 0, "physical thickness"),
        "Luminosity in [0, 255]": (
            (raw["Minimum_of_Luminosity"] < 0) | (raw["Maximum_of_Luminosity"] > 255),
            "8-bit grey levels"),
        "X_Maximum <= Length_of_Conveyer": (
            raw["X_Maximum"] > raw["Length_of_Conveyer"], "defect lies within conveyor width"),
        "LogOfAreas == log10(Pixels_Areas)": (
            (raw["LogOfAreas"] - np.log10(raw["Pixels_Areas"])).abs() > 1e-3, "|diff| <= 1e-3"),
        "Pixels_Areas <= bounding-box area": (
            raw["Pixels_Areas"] > (raw["X_Maximum"] - raw["X_Minimum"] + 1)
            * (raw["Y_Maximum"] - raw["Y_Minimum"] + 1), "area fits its box (inclusive pixels)"),
    }
    for col in C.UNIT_INTERVAL_FEATURES:
        checks[f"{col} in [0, 1]"] = (
            (raw[col] < -eps) | (raw[col] > 1 + eps), "documented ratio/sigmoid")
    rows = [
        {"check": k, "n_violations": int(mask.sum()), "rule": rule}
        for k, (mask, rule) in checks.items()
    ]
    return pd.DataFrame(rows)


def class_distribution(y: pd.Series) -> pd.DataFrame:
    counts = y.value_counts().reindex(C.TARGETS)
    out = pd.DataFrame({"count": counts, "percent": (100 * counts / counts.sum()).round(2)})
    out["imbalance_ratio_vs_largest"] = (counts.max() / counts).round(2)
    return out


# ---------------------------------------------------------------- univariate
def describe_with_shape(X: pd.DataFrame) -> pd.DataFrame:
    d = X.describe().T
    d["skew"] = X.skew()
    d["kurtosis"] = X.kurt()
    return d


def outlier_summary(X: pd.DataFrame, z_thresh: float = 3.0) -> pd.DataFrame:
    """Counts of points beyond 1.5*IQR fences and |z| > z_thresh (flags only; nothing removed)."""
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    iqr_out = ((X < lo) | (X > hi)).sum()
    z = (X - X.mean()) / X.std(ddof=0)
    z_out = (z.abs() > z_thresh).sum()
    return pd.DataFrame({
        "iqr_lower_fence": lo, "iqr_upper_fence": hi,
        "n_iqr_outliers": iqr_out, "pct_iqr_outliers": (100 * iqr_out / len(X)).round(2),
        "n_abs_z_gt_3": z_out, "pct_abs_z_gt_3": (100 * z_out / len(X)).round(2),
    }).sort_values("pct_iqr_outliers", ascending=False)


def outliers_by_class(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Share of each class's rows that contain >=1 IQR outlier: tests 'outliers are errors' vs 'outliers are a class'."""
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    any_out = ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).any(axis=1)
    return (any_out.groupby(y, observed=True).mean().mul(100).round(1)
            .rename("pct_rows_with_any_iqr_outlier").reindex(C.TARGETS).to_frame())


# ---------------------------------------------------------------- multivariate
def high_corr_pairs(X: pd.DataFrame, thresh: float = 0.8, method: str = "spearman") -> pd.DataFrame:
    corr = X.corr(method=method)
    iu = np.triu_indices_from(corr, k=1)
    pairs = pd.DataFrame({
        "feature_a": corr.index[iu[0]], "feature_b": corr.columns[iu[1]], "rho": corr.values[iu]
    })
    pairs["abs_rho"] = pairs["rho"].abs()
    return pairs[pairs["abs_rho"] >= thresh].sort_values("abs_rho", ascending=False).reset_index(drop=True)


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    """VIF per feature (statsmodels, with intercept).

    VIF >= 1e6 is reported as "perfect/near-perfect": with an exact linear
    dependency (e.g. A300 + A400 = 1) the design matrix is rank-deficient and the
    numeric value is meaningless, so the expected statsmodels warnings are silenced.
    """
    import warnings

    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from statsmodels.tools.tools import add_constant

    Xc = add_constant(X.astype(float), has_constant="add")
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")
        vals = [variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])]
    out = pd.DataFrame({"feature": X.columns, "VIF": vals}).sort_values("VIF", ascending=False)
    out["band"] = pd.cut(out["VIF"], [0, 5, 10, 1e6, np.inf],
                         labels=["<5", "5-10", ">10", "perfect/near-perfect"],
                         include_lowest=True).astype(str)
    return out.reset_index(drop=True)


def condition_number(X: pd.DataFrame) -> float:
    """Condition number of the standardised design matrix (scale-free collinearity summary)."""
    Z = (X - X.mean()) / X.std(ddof=0)
    return float(np.linalg.cond(Z.values))


def class_separation(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Kruskal-Wallis H per feature across the 7 classes, with epsilon-squared effect size.

    Non-parametric because most features are heavily skewed. Descriptive only:
    no feature is selected or dropped on this basis in Phase 2.
    """
    from scipy.stats import kruskal

    n, k = len(y), y.nunique()
    rows = []
    for col in X.columns:
        groups = [X.loc[y == c, col].values for c in y.cat.categories if (y == c).any()]
        if X[col].nunique() < 2:
            continue
        h, p = kruskal(*groups)
        rows.append({"feature": col, "H": h, "p_value": p,
                     "epsilon_sq": (h - k + 1) / (n - k)})
    return pd.DataFrame(rows).sort_values("epsilon_sq", ascending=False).reset_index(drop=True)


def class_medians(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    return X.groupby(y, observed=True).median().reindex(C.TARGETS)
