"""Feature sets, stateless feature engineering, and model-specific preprocessors.

Everything here is either stateless (row-wise formulas) or a sklearn transformer that
is fitted inside a Pipeline, so it only ever learns from the training fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import config as C

# Exactly derivable from other columns (verified in notebook 03, max abs error <= 1e-4):
#   TypeOfSteel_A400 = 1 - TypeOfSteel_A300
#   LogOfAreas       = log10(Pixels_Areas)
#   X_Maximum        = X_Minimum + 10**Log_X_Index
#   Y_Maximum        = Y_Minimum + 10**Log_Y_Index
STRUCTURAL_COPIES = ["TypeOfSteel_A400", "LogOfAreas", "X_Maximum", "Y_Maximum"]

# Row-wise engineered features (justified by EDA F5: Sum_of_Luminosity ~ area x brightness)
ENGINEERED = ["Mean_Luminosity", "Luminosity_Range"]

FEATURE_SETS = {
    "full": list(C.FEATURES),
    "reduced": [f for f in C.FEATURES if f not in STRUCTURAL_COPIES],
}
FEATURE_SETS["reduced_eng"] = FEATURE_SETS["reduced"] + ENGINEERED

# Strictly positive, heavily right-skewed (|skew| > 2 on the training set, EDA notebook 02).
# log10 is stateless, so it cannot leak; it is applied for the linear model only.
LOG_FEATURES = ["Pixels_Areas", "X_Perimeter", "Y_Perimeter", "Sum_of_Luminosity",
                "Outside_X_Index", "Y_Minimum", "Y_Maximum", "Steel_Plate_Thickness"]
BINARY = ["TypeOfSteel_A300", "TypeOfSteel_A400"]


def add_engineered(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["Mean_Luminosity"] = X["Sum_of_Luminosity"] / X["Pixels_Areas"]
    X["Luminosity_Range"] = X["Maximum_of_Luminosity"] - X["Minimum_of_Luminosity"]
    return X


def _engineered_names(_, input_features):
    return np.array(list(input_features) + ENGINEERED)


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Picks a fixed, ordered list of columns (picklable, unlike a lambda)."""

    def __init__(self, columns: list[str]):
        self.columns = columns

    def fit(self, X, y=None):
        missing = set(self.columns) - set(X.columns)
        if missing:
            raise KeyError(f"missing input columns: {sorted(missing)}")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return X[self.columns]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns)


def build_preprocessor(model_kind: str, feature_set: str = "reduced") -> Pipeline:
    """Preprocessing pipeline for 'linear' or 'tree' models on a named feature set.

    linear: engineer -> select -> log10 (skewed, positive) -> StandardScaler (continuous);
            binary columns passed through unscaled.
    tree:   engineer -> select (no scaling or transforms; trees are invariant to monotone maps).
    """
    cols = FEATURE_SETS[feature_set]
    steps = [("engineer", FunctionTransformer(add_engineered, feature_names_out=_engineered_names)
              if any(c in ENGINEERED for c in cols) else "passthrough"),
             ("select", ColumnSelector(cols))]
    if model_kind == "tree":
        pass
    elif model_kind == "linear":
        logs = [c for c in cols if c in LOG_FEATURES]
        binary = [c for c in cols if c in BINARY]
        other = [c for c in cols if c not in logs + binary]
        steps.append(("transform", ColumnTransformer([
            ("log_scale", Pipeline([("log", FunctionTransformer(np.log10, feature_names_out="one-to-one")),
                                    ("scale", StandardScaler())]), logs),
            ("scale", StandardScaler(), other),
            ("binary", "passthrough", binary),
        ], verbose_feature_names_out=False)))
    else:
        raise ValueError(model_kind)
    pipe = Pipeline(steps)
    pipe.set_output(transform="pandas")
    return pipe
