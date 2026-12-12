"""Inference layer used by the Streamlit app (and tests): input validation, prediction,
per-plate SHAP explanation and scope checks. No Streamlit imports here, so it is unit-testable.

The saved model expects the original 27-column UCI schema; it selects its 23 features internally.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as C

MODEL_DIR = C.PROJECT_ROOT / "models"
MODEL_FILE = "lgbm_temperature.joblib"
SETTING_KEYS = ["Length_of_Conveyer", "Steel_Plate_Thickness", "TypeOfSteel_A300"]
CLASSES = list(C.TARGETS)
DEFAULT_REVIEW_THRESHOLD = 0.6  # descriptive operating point from Phase 5 (OOF); a user setting, not tuned on test


# ----------------------------------------------------------------------------- artifacts
@dataclass
class Artifacts:
    model: object
    card: dict
    known_settings: set
    ranges: pd.DataFrame          # per-feature training min / max


def build_reference_files(model_dir: Path = MODEL_DIR) -> None:
    """Write training-derived scope files next to the model (training rows only)."""
    from . import data
    train, _ = data.train_test_frames(data.load_dataset())
    settings = train[SETTING_KEYS].drop_duplicates().astype(float).values.tolist()
    (model_dir / "known_settings.json").write_text(json.dumps({"keys": SETTING_KEYS, "settings": settings}, indent=0))
    rng = train[C.FEATURES].agg(["min", "max"]).T
    rng.to_csv(model_dir / "feature_ranges.csv")


def load_artifacts(model_dir: Path = MODEL_DIR) -> Artifacts:
    model = joblib.load(model_dir / MODEL_FILE)
    card = json.loads((model_dir / "model_card.json").read_text())
    ks = json.loads((model_dir / "known_settings.json").read_text())
    known = {tuple(float(v) for v in s) for s in ks["settings"]}
    ranges = pd.read_csv(model_dir / "feature_ranges.csv", index_col=0)
    return Artifacts(model, card, known, ranges)


# ----------------------------------------------------------------------------- validation
@dataclass
class Validation:
    clean: pd.DataFrame                     # rows that passed (original index kept), 27 features, float
    errors: pd.DataFrame                    # row, column, message  (row rejected)
    warnings: pd.DataFrame                  # row, column, message  (row kept, flagged)
    schema_errors: list = field(default_factory=list)   # file-level problems (nothing predicted)

    @property
    def ok(self) -> bool:
        return not self.schema_errors and len(self.clean) > 0


def _issues(mask: pd.Series, column: str, message: str) -> list[dict]:
    return [{"row": i, "column": column, "message": message} for i in mask[mask].index]


def validate(df: pd.DataFrame, ranges: pd.DataFrame | None = None) -> Validation:
    """Check an input frame against the 27-feature schema and physical rules.

    Errors reject a row (the model must not see it). Warnings keep the row but flag it.
    """
    empty = pd.DataFrame(columns=["row", "column", "message"])
    if df is None or len(df) == 0:
        return Validation(pd.DataFrame(columns=C.FEATURES), empty, empty, ["The input has no rows."])
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in C.FEATURES if c not in df.columns]
    if missing:
        return Validation(pd.DataFrame(columns=C.FEATURES), empty, empty,
                          [f"Missing required column(s): {', '.join(missing)}"])
    dup = df.columns[df.columns.duplicated()].tolist()
    if dup:
        return Validation(pd.DataFrame(columns=C.FEATURES), empty, empty, [f"Duplicated column(s): {', '.join(dup)}"])

    X = df[C.FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
    err, warn = [], []
    for col in C.FEATURES:
        bad = X[col].isna() & df[col].notna() & (df[col].astype(str).str.strip() != "")
        err += _issues(bad, col, "not a number")
        err += _issues(df[col].isna() | (df[col].astype(str).str.strip() == ""), col, "missing value")
        err += _issues(np.isinf(X[col]), col, "infinite value")

    v = X.fillna(0.0)  # rules below only matter for rows without missing values (those are rejected anyway)
    for col in C.BINARY_FEATURES:
        err += _issues(~v[col].isin([0, 1]), col, "must be 0 or 1")
    err += _issues((v.TypeOfSteel_A300 + v.TypeOfSteel_A400) != 1, "TypeOfSteel_A300/A400", "exactly one steel type must be 1")
    err += _issues(v.X_Minimum > v.X_Maximum, "X_Minimum", "X_Minimum is larger than X_Maximum")
    err += _issues(v.Y_Minimum > v.Y_Maximum, "Y_Minimum", "Y_Minimum is larger than Y_Maximum")
    err += _issues(v.Minimum_of_Luminosity > v.Maximum_of_Luminosity, "Minimum_of_Luminosity", "minimum luminosity above maximum")
    err += _issues(v.Pixels_Areas <= 0, "Pixels_Areas", "area must be positive")
    err += _issues((v.X_Perimeter <= 0) | (v.Y_Perimeter <= 0), "X_Perimeter/Y_Perimeter", "perimeters must be positive")
    err += _issues(v.Steel_Plate_Thickness <= 0, "Steel_Plate_Thickness", "thickness must be positive")
    err += _issues(v.Length_of_Conveyer <= 0, "Length_of_Conveyer", "conveyor length must be positive")
    err += _issues((v.Minimum_of_Luminosity < 0) | (v.Maximum_of_Luminosity > 255), "Luminosity", "grey levels must be in [0, 255]")
    for col in C.UNIT_INTERVAL_FEATURES:
        err += _issues((v[col] < -1e-6) | (v[col] > 1 + 1e-6), col, "must be between 0 and 1")
    err += _issues((v.Orientation_Index < -1 - 1e-6) | (v.Orientation_Index > 1 + 1e-6), "Orientation_Index", "must be between -1 and 1")
    err += _issues((v.Luminosity_Index < -1 - 1e-6) | (v.Luminosity_Index > 1 + 1e-6), "Luminosity_Index", "must be between -1 and 1")

    # Structural copies: the model ignores them, so inconsistency is a warning (it signals a data-entry problem)
    with np.errstate(divide="ignore", invalid="ignore"):
        warn += _issues((v.LogOfAreas - np.log10(v.Pixels_Areas.clip(lower=1e-12))).abs() > 1e-3, "LogOfAreas",
                        "does not equal log10(Pixels_Areas); please check the measurement")
        warn += _issues((v.X_Maximum - v.X_Minimum - 10 ** v.Log_X_Index).abs() > np.maximum(1.5, 1e-3 * 10 ** v.Log_X_Index), "Log_X_Index",
                        "X_Maximum − X_Minimum does not match 10^Log_X_Index")
        warn += _issues((v.Y_Maximum - v.Y_Minimum - 10 ** v.Log_Y_Index).abs() > np.maximum(1.5, 1e-3 * 10 ** v.Log_Y_Index), "Log_Y_Index",
                        "Y_Maximum − Y_Minimum does not match 10^Log_Y_Index")
    warn += _issues(v.X_Maximum > v.Length_of_Conveyer, "X_Maximum", "defect extends beyond the conveyor width")
    if ranges is not None:
        for col in C.FEATURES:
            lo, hi = ranges.loc[col, "min"], ranges.loc[col, "max"]
            warn += _issues((v[col] < lo) | (v[col] > hi), col, f"outside the training range [{lo:g}, {hi:g}]")

    errors = pd.DataFrame(err, columns=["row", "column", "message"]).drop_duplicates()
    warnings = pd.DataFrame(warn, columns=["row", "column", "message"]).drop_duplicates()
    rejected = set(errors["row"])
    clean = X.loc[[i for i in X.index if i not in rejected]]
    warnings = warnings[~warnings["row"].isin(rejected)]
    return Validation(clean, errors.sort_values("row"), warnings.sort_values("row"))


# ----------------------------------------------------------------------------- prediction
def predict(art: Artifacts, X: pd.DataFrame, review_threshold: float = DEFAULT_REVIEW_THRESHOLD) -> pd.DataFrame:
    """Predicted class, calibrated probabilities, confidence, routing and scope flags (index preserved)."""
    proba = pd.DataFrame(art.model.predict_proba(X[C.FEATURES]), columns=list(art.model.classes_), index=X.index)
    proba = proba[CLASSES]
    out = pd.DataFrame(index=X.index)
    out["predicted_fault"] = proba.idxmax(axis=1)
    out["confidence"] = proba.max(axis=1)
    second = proba.apply(lambda r: r.drop(r.idxmax()).idxmax(), axis=1)
    out["runner_up"] = second
    out["runner_up_prob"] = [proba.loc[i, c] for i, c in zip(proba.index, second)]
    out["known_setting"] = [tuple(float(x) for x in r) in art.known_settings for r in X[SETTING_KEYS].values]
    out["decision"] = np.where(out["confidence"] >= review_threshold, "auto-sort", "send to inspector")
    out.loc[~out["known_setting"], "decision"] = "send to inspector"
    for c in CLASSES:
        out[f"p_{c}"] = proba[c]
    return out


def explain(art: Artifacts, X: pd.DataFrame, target_class: str | None = None) -> pd.DataFrame:
    """Per-feature SHAP contribution (tempered log-odds) for each row toward `target_class`
    (default: each row's predicted class). Same method as Phase 6 (D37)."""
    import shap

    k = len(art.model.calibrated_classifiers_)
    total, feats = 0, None
    for cc in art.model.calibrated_classifiers_:
        pipe = cc.estimator
        Z = pipe[:-1].transform(X[C.FEATURES])
        sv = np.asarray(shap.TreeExplainer(pipe[-1]).shap_values(Z))
        if sv.ndim == 3 and sv.shape[1] != Z.shape[1]:
            sv = sv.transpose(0, 2, 1)
        order = [list(art.model.classes_).index(c) for c in CLASSES]
        total = total + float(cc.calibrators[0].beta_) * sv[:, :, order]
        feats = list(Z.columns)
    sv = total / k                                         # (rows, features, classes)
    if target_class is None:
        idx = predict(art, X)["predicted_fault"].map(CLASSES.index).values
    else:
        idx = np.full(len(X), CLASSES.index(target_class))
    vals = sv[np.arange(len(X)), :, idx]
    return pd.DataFrame(vals, index=X.index, columns=feats)


def template(n: int = 0) -> pd.DataFrame:
    """Empty (or n-row zero) frame with the exact required columns."""
    return pd.DataFrame(np.zeros((n, len(C.FEATURES))), columns=C.FEATURES)
