"""Model performance: saved test and cross-validation results, calibration, and limitations."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from components import charts, data, ui
from components.data import MODEL_NAMES, nice
from steel_defects import inference as I


def _comparison() -> None:
    t, cv = data.table("06_test_metrics"), data.table("05_final_candidates")
    ui.section("Three models, one test", "All models were tuned and calibrated the same way. The choice was made on cross-validation, before the test plates were used.")
    d = pd.DataFrame({"model": list(MODEL_NAMES.values()), "cv": cv.loc[list(MODEL_NAMES), "macro_f1"].values,
                      "test": t.loc[list(MODEL_NAMES), "macro_f1"].values, "lo": t.loc[list(MODEL_NAMES), "macro_f1_lo"].values,
                      "hi": t.loc[list(MODEL_NAMES), "macro_f1_hi"].values})
    st.altair_chart(charts.model_comparison(d), width="stretch", theme=None)
    show = pd.DataFrame({
        "Test macro-F1 [95% CI]": [f"{r.macro_f1:.3f} [{r.macro_f1_lo:.3f}, {r.macro_f1_hi:.3f}]" for r in t.loc[list(MODEL_NAMES)].itertuples()],
        "CV macro-F1": [f"{cv.loc[m, 'macro_f1']:.3f} ± {cv.loc[m, 'macro_f1_sd']:.3f}" for m in MODEL_NAMES],
        "Accuracy": [f"{v:.3f}" for v in t.loc[list(MODEL_NAMES), "accuracy"]], "Log loss": [f"{v:.3f}" for v in t.loc[list(MODEL_NAMES), "log_loss"]],
        "Brier": [f"{v:.3f}" for v in t.loc[list(MODEL_NAMES), "brier"]], "Calibration error": [f"{v:.3f}" for v in t.loc[list(MODEL_NAMES), "ece_top_label"]],
        "ROC AUC": [f"{v:.3f}" for v in t.loc[list(MODEL_NAMES), "roc_auc_ovr_macro"]]}, index=pd.Index(MODEL_NAMES.values(), name="Model"))
    st.dataframe(show, width="stretch")
    st.caption("On the test plates LightGBM and Random Forest are tied on macro-F1. LightGBM's probabilities are better (lower log loss), and it was ahead in cross-validation.")


def _faults() -> None:
    ui.section("Results for each fault type")
    pc, cm = data.table("06_test_per_class"), data.table("06_test_confusion_counts")
    ci = pc["f1_ci"].str.strip("[]").str.split(",", expand=True).astype(float)
    d = pd.DataFrame({"fault": [nice(c) for c in pc.index], "f1": pc.f1.values, "lo": ci[0].values, "hi": ci[1].values, "ci": pc.f1_ci.values,
                      "precision": pc.precision.values, "recall": pc.recall.values, "support": pc.support.values})
    left, right = st.columns([1, 1.3], gap="large")
    with left:
        ui.subhead("F1 by fault", "Wide intervals mean few test plates.")
        st.altair_chart(charts.per_class(d), width="stretch", theme=None)
    with right:
        ui.subhead("Confusion matrix", "Rows are the true fault, columns the prediction.")
        mode = st.segmented_control("Show", ["Plates", "Share of true fault"], default="Plates", key="cm_mode", label_visibility="collapsed", required=True)
        share = cm.div(cm.sum(axis=1), axis=0)
        label = cm.astype(str) if mode == "Plates" else share.map(lambda v: f"{v:.0%}")
        for f in (share, label):
            f.index, f.columns = [nice(c) for c in f.index], [nice(c) for c in f.columns]
        st.altair_chart(charts.heatmap(share, "True fault", mode, ".0%", list(share.index), "Predicted fault", label, 42), width="stretch", theme=None)
    with st.expander("Per-fault figures as a table", icon=":material/table_chart:"):
        st.dataframe(d.rename(columns={"fault": "Fault", "f1": "F1", "ci": "F1 95% CI", "precision": "Precision", "recall": "Recall", "support": "Test plates"})
                     [["Fault", "Precision", "Recall", "F1", "F1 95% CI", "Test plates"]].round(3), hide_index=True, width="stretch")


def _calibration(threshold: float) -> None:
    ui.section("Can the confidence be trusted?")
    left, right = st.columns(2, gap="large")
    with left:
        ui.subhead("Reliability on the test plates", "On the dashed line, a stated 80% is right 80% of the time. Larger dots hold more plates.")
        other = st.selectbox("Compare with", ["rf", "logreg", None], index=2, format_func=lambda k: MODEL_NAMES[k] if k else "Deployed model only", key="rel_other")
        st.altair_chart(charts.reliability(data.table("06_test_reliability_bins", None), other, MODEL_NAMES), width="stretch", theme=None)
    with right:
        sel = data.table("05_selective_prediction", None)
        near = sel.iloc[(sel.threshold - threshold).abs().argmin()]
        ui.subhead("What the review threshold does", "Cross-validation results. Move the slider in the sidebar to see the trade-off.")
        a, b = st.columns(2)
        a.metric("Auto-sorted", f"{near.coverage:.0%}")
        b.metric("Correct when auto-sorted", f"{near.accuracy_auto:.0%}")
        st.altair_chart(charts.selective(sel, threshold), width="stretch", theme=None)
    cal = data.table("05_calibration_summary", None).query("model == 'lgbm'")
    show = pd.DataFrame({"Method": cal.calibration.str.capitalize(), "Macro-F1": cal.macro_f1_mean, "Log loss": cal.log_loss_mean, "Brier": cal.brier_mean, "Calibration error": cal.ece_top_label_mean})
    with st.expander("Calibration methods compared (LightGBM, cross-validation)", icon=":material/table_chart:"):
        st.dataframe(show.round(3), hide_index=True, width="stretch")
        st.caption("Temperature scaling was chosen by a rule fixed in advance: lowest log loss without a significant loss of macro-F1.")


def _limits() -> None:
    g = data.table("05_grouped_vs_stratified", None).query("model == 'lgbm' and variant == 'tuned'").iloc[0]
    u = data.table("06_test_unseen_settings", None).query("model == 'lgbm' and unseen_setting").iloc[0]
    share = data.table("06_shap_setting_share").loc["all classes", "setting_share"]
    f1 = data.table("06_test_per_class")["f1"]
    ui.section("Limitations: read before relying on a prediction")
    rows = [
        ("Three faults are often confused", f"Pastry, Bumps and Other Faults overlap in the measurements (test F1 {f1['Pastry']:.2f}, {f1['Bumps']:.2f} and {f1['Other_Faults']:.2f}), and Other Faults is a catch-all label. Use the inspector queue for these."),
        ("Known production settings only", f"About {share:.0%} of the model's reasoning uses conveyor length, plate thickness and steel type. With whole settings held out, macro-F1 fell by {g['drop']:.2f}; on the {u.n} test plates from unseen settings, accuracy was {u.accuracy:.0%}. The app sends such plates to an inspector."),
        ("Few examples of rare faults", "Stains has 14 test plates and Dirtiness 11, so their scores are uncertain."),
        ("Explanations are not causes", "They describe the model. Correlated measurements can share or swap credit."),
        ("One public data set", "There are no plate or batch identifiers. Performance on another plant must be validated again before use."),
    ]
    st.html('<ul class="sv-limits">' + "".join(f"<li><b>{a}</b><span>{b}</span></li>" for a, b in rows) + "</ul>")


def render(art: I.Artifacts, threshold: float) -> None:
    h = data.headline()
    ui.page_header("Model performance", "Every figure is read from the saved experiment results. The 389 test plates were used once, after the model had been chosen.")
    ui.stats([(f"{h['cv_f1']:.3f}", f"validation macro-F1 (± {h['cv_sd']:.3f} over 15 folds)"), (f"{h['f1']:.3f}", f"test macro-F1 (95% CI {h['f1_lo']:.3f} to {h['f1_hi']:.3f})"),
              (f"{h['acc']:.3f}", "test accuracy"), (f"{h['log_loss']:.3f}", "test log loss"), (f"{h['ece']:.3f}", "test calibration error")], highlight=1)
    _comparison()
    _faults()
    _calibration(threshold)
    _limits()
