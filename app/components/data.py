"""Cached, read-only access to the saved model and the saved experiment results.

Nothing is trained or recomputed here: every number shown in the app comes from models/, reports/tables/,
reports/experiments/ or data/. Explanations are produced by steel_defects.inference.explain (unchanged).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from steel_defects import config as C
from steel_defects import inference as I

SAMPLE = C.PROJECT_ROOT / "data" / "sample" / "sample_batch.csv"
EXPERIMENTS = C.PROJECT_ROOT / "reports" / "experiments"
MODEL_NAMES = {"lgbm": "LightGBM (deployed)", "rf": "Random Forest", "logreg": "Logistic Regression"}
EXACT_COPIES = ["X_Maximum", "Y_Maximum", "TypeOfSteel_A400", "LogOfAreas"]  # validated, but not used by the model

LABELS = {
    "X_Minimum": "X minimum", "X_Maximum": "X maximum",
    "Y_Minimum": "Y minimum", "Y_Maximum": "Y maximum",
    "Pixels_Areas": "Defect area (pixels)", "X_Perimeter": "Perimeter, X", "Y_Perimeter": "Perimeter, Y",
    "LogOfAreas": "Log of area", "Log_X_Index": "Log X extent", "Log_Y_Index": "Log Y extent",
    "Sum_of_Luminosity": "Total luminosity", "Minimum_of_Luminosity": "Darkest grey level",
    "Maximum_of_Luminosity": "Brightest grey level", "Luminosity_Index": "Luminosity index",
    "Length_of_Conveyer": "Conveyor length", "Steel_Plate_Thickness": "Plate thickness",
    "TypeOfSteel_A300": "Steel type A300", "TypeOfSteel_A400": "Steel type A400",
    "Edges_Index": "Edges index", "Empty_Index": "Empty index", "Square_Index": "Square index",
    "Outside_X_Index": "Outside X index", "Edges_X_Index": "Edges X index", "Edges_Y_Index": "Edges Y index",
    "Outside_Global_Index": "Outside global index", "Orientation_Index": "Orientation index",
    "SigmoidOfAreas": "Sigmoid of area",
}
assert set(LABELS) == set(C.FEATURES)


def nice(fault: str) -> str:
    return fault.replace("_", " ")


@st.cache_resource(show_spinner="Loading the trained model…")
def artifacts() -> I.Artifacts:
    import shap  # noqa: F401 - slow to import; done here so that the first explanation is quick
    return I.load_artifacts()


@st.cache_data(show_spinner=False)
def sample_batch() -> pd.DataFrame:
    return pd.read_csv(SAMPLE)


@st.cache_data(show_spinner=False)
def table(name: str, index_col: int | None = 0) -> pd.DataFrame:
    return pd.read_csv(C.TABLES / f"{name}.csv", index_col=index_col)


@st.cache_data(show_spinner=False)
def fidelity() -> dict:
    return json.loads((C.TABLES / "06_shap_fidelity.json").read_text())


@st.cache_data(show_spinner=False)
def test_shap() -> tuple[np.ndarray, list[str], pd.DataFrame, pd.Series]:
    """Saved Phase 6 SHAP values of the 389 test plates, their measurements and their true fault."""
    z = np.load(EXPERIMENTS / "06_shap_values.npz", allow_pickle=True)
    rows = z["test_row_id"]
    feats = list(z["test_features"])
    df = plates().loc[rows]
    return z["test_shap"], feats, df[feats], df["Fault"]


@st.cache_data(show_spinner=False)
def plates() -> pd.DataFrame:
    """The full labelled data set (1,941 historical plates) with its fixed train/test split."""
    return pd.read_csv(C.DATA_PROCESSED / "steel_faults_labeled.csv")


@st.cache_data(show_spinner=False)
def explain(values: tuple, target: str) -> pd.Series:
    """SHAP contributions of one plate (27 values in C.FEATURES order) toward `target`; cached per plate."""
    X = pd.DataFrame([values], columns=C.FEATURES)
    return I.explain(artifacts(), X, target).iloc[0]


def headline() -> dict:
    """Headline results, read from the saved tables."""
    t = table("06_test_metrics").loc["lgbm"]
    cv = table("05_final_candidates").loc["lgbm"]
    return {"cv_f1": cv["macro_f1"], "cv_sd": cv["macro_f1_sd"], "f1": t["macro_f1"], "f1_lo": t["macro_f1_lo"],
            "f1_hi": t["macro_f1_hi"], "acc": t["accuracy"], "log_loss": t["log_loss"], "brier": t["brier"],
            "ece": t["ece_top_label"], "auc": t["roc_auc_ovr_macro"]}
