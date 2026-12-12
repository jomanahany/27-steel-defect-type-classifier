"""Model pipeline factory: preprocessing + estimator in one sklearn Pipeline.

The same factory is used for CV, tuning, the final fit and the Streamlit app, so the
deployed object is exactly what was validated. Default hyperparameters are library
defaults; only settings that do not change the learning problem are fixed
(random_state, n_jobs, verbosity, max_iter for solver convergence).
"""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from . import config as C
from .features import build_preprocessor

MODELS = ("logreg", "rf", "lgbm")
KIND = {"logreg": "linear", "rf": "tree", "lgbm": "tree"}


def make_estimator(name: str, class_weight: str | None = None, **params):
    """Library defaults + fixed non-learning settings; `params` override anything (incl. n_jobs)."""
    if name == "logreg":
        # sklearn 1.10: regularisation is `alpha` (= 1/C); default alpha=1.0 is the old C=1.
        return LogisticRegression(**{"class_weight": class_weight, "max_iter": 5000,
                                     "random_state": C.RANDOM_STATE, **params})
    if name == "rf":
        return RandomForestClassifier(**{"class_weight": class_weight, "random_state": C.RANDOM_STATE,
                                         "n_jobs": -1, **params})
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**{"class_weight": class_weight, "random_state": C.RANDOM_STATE,
                                 "n_jobs": -1, "verbose": -1, **params})
    raise ValueError(name)


def make_pipeline(model: str, feature_set: str = "reduced", class_weight: str | None = "balanced",
                  **params) -> Pipeline:
    return Pipeline([
        ("prep", build_preprocessor(KIND[model], feature_set)),
        ("clf", make_estimator(model, class_weight, **params)),
    ])
