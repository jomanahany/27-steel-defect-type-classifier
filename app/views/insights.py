"""AI insights: global, per-fault and per-plate SHAP explanations (saved Phase 6 values plus the live explainer)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from components import charts, data, ui
from components.data import nice
from steel_defects import config as C
from steel_defects import inference as I

ALL = "All faults"


def _global() -> None:
    imp = data.table("06_shap_importance")
    share = data.table("06_shap_setting_share")["setting_share"]
    ui.section("What drives the model", "Average size of each measurement's contribution over the 389 held-out plates. A longer bar means more influence, in either direction.")
    pick = st.segmented_control("Fault", [ALL] + I.CLASSES, default=ALL, format_func=nice, key="imp_fault", required=True)
    col = "mean_all" if pick == ALL else pick
    left, right = st.columns([1.7, 1], gap="large")
    with left:
        st.altair_chart(charts.importance_bars(imp[col], I.SETTING_KEYS, 12), width="stretch", theme=None)
    with right:
        s = share["all classes" if pick == ALL else pick]
        best = imp[col].drop(I.SETTING_KEYS).sort_values(ascending=False).index[:3]
        st.metric("Share from production settings", f"{s:.0%}")
        st.markdown(f"Conveyor length, plate thickness and steel type describe **how the plate was made**, not the defect. "
                    f"They carry {s:.0%} of the attribution for {'all faults together' if pick == ALL else nice(pick)}.")
        st.markdown("Strongest defect measurements: " + ", ".join(f"**{nice(f)}**" for f in best) + ".")
        ui.note("Where this share is high, expect weaker results on a production setting the model has not seen.", "hold", "tune")


def _by_class() -> None:
    imp = data.table("06_shap_importance")
    ui.section("How the faults differ", "The same measure, side by side for every fault. Each column shows what the model looks at for that fault.")
    top = imp.sort_values("mean_all", ascending=False).head(12)[I.CLASSES]
    top.index, top.columns = [nice(f) for f in top.index], [nice(c) for c in top.columns]
    st.altair_chart(charts.heatmap(top, "Measurement", "Mean |SHAP|", ".2f", list(top.index)), width="stretch", theme=None)


def _dependence() -> None:
    sv, feats, X, truth = data.test_shap()
    ui.section("How a measurement changes the score", "Each dot is one held-out plate. Above the line, the value pushed the plate toward the fault; below it, away.")
    a, b = st.columns(2)
    target = a.selectbox("Fault", I.CLASSES, index=I.CLASSES.index("K_Scatch"), format_func=nice, key="dep_fault")
    ranked = data.table("06_shap_importance")[target].sort_values(ascending=False).index.tolist()
    feature = b.selectbox("Measurement (strongest first)", ranked, format_func=nice, key=f"dep_feature_{target}")
    st.altair_chart(charts.dependence(X[feature], sv[:, feats.index(feature), I.CLASSES.index(target)], truth, feature, target), width="stretch", theme=None)


def _local(art: I.Artifacts, threshold: float) -> None:
    ui.section("One plate, two faults", "Compare the case for two faults on the same plate. Both charts use the same scale.")
    samples = data.sample_batch().set_index("plate_id")
    a, b, c = st.columns(3)
    plate = a.selectbox("Example plate", samples.index.tolist(), index=samples.index.get_loc("P028"), key="cmp_plate")
    X = samples.loc[[plate], C.FEATURES].astype(float)
    row = I.predict(art, X, threshold).iloc[0]
    first = b.selectbox("First fault", I.CLASSES, index=I.CLASSES.index(row["predicted_fault"]), format_func=nice, key=f"cmp_a_{plate}")
    second = c.selectbox("Second fault", I.CLASSES, index=I.CLASSES.index(row["runner_up"]), format_func=nice, key=f"cmp_b_{plate}")
    ui.note(f"Plate {plate}: {nice(row['predicted_fault'])} at {row['confidence']:.1%}, then {nice(row['runner_up'])} at {row['runner_up_prob']:.1%}.", glyph="balance")
    with st.spinner("Computing the explanations…"):
        e = {t: data.explain(tuple(X.iloc[0]), t) for t in (first, second)}
    limit = float(max(s.abs().max() for s in e.values())) * 1.08
    for k, (col, target) in enumerate(zip(st.columns(2, gap="large"), (first, second))):
        with col:
            ui.subhead(f"{nice(target)}: {row[f'p_{target}']:.1%}")
            st.altair_chart(charts.shap_bars(e[target], X.iloc[0], target, top=9, limit=limit), width="stretch", theme=None, key=f"cmp_chart_{k}")


def render(art: I.Artifacts, threshold: float) -> None:
    ui.page_header("AI insights and explainability", "See what the model has learned, how each fault type is recognised, and why a single plate was classified the way it was.")
    _global()
    _by_class()
    _dependence()
    _local(art, threshold)
    f = data.fidelity()
    ui.section("How far to trust these explanations")
    ui.facts([
        ("Method", "TreeSHAP on each of the five calibrated LightGBM models, scaled by its temperature and averaged"),
        ("Agreement", f"The explained score picks the same fault as the deployed model for {f['argmax_agreement']:.1%} of test plates"),
        ("Probability gap", f"{f['mean_abs_prob_diff']:.3f} on average and {f['max_abs_prob_diff']:.3f} at most, because the app averages probabilities and SHAP explains averaged log-odds"),
        ("Meaning", "SHAP describes the model, not physical causes. Correlated measurements can share or swap credit"),
    ])
