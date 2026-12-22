"""Strengths and weaknesses: where the model can be trusted and where a plate should go to an inspector.
Every number is read from reports/experiments/07_slices*.csv and 07_confusions.csv (scripts/run_extras.py)."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from components import theme as T, ui
from components.charts import ORDER, _style, heatmap
from components.data import EXPERIMENTS, nice

SEGMENTS = ["Model confidence", "Setting frequency", "Defect size (area)", "Plate thickness", "Position across strip",
            "Steel type", "Conveyor length", "Mean brightness"]
HELP = {
    "Model confidence": "the calibrated confidence of the prediction",
    "Setting frequency": "how many training plates share this plate's conveyor length, thickness and steel type",
    "Defect size (area)": "area quartiles of the training plates",
    "Plate thickness": "recorded thickness",
    "Position across strip": "left edge of the defect (X minimum)",
    "Steel type": "A300 or A400",
    "Conveyor length": "thirds of the training plates",
    "Mean brightness": "total luminosity divided by area, in thirds",
}


@st.cache_data(show_spinner=False)
def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(EXPERIMENTS / name)


def _by_group(sl: pd.DataFrame, cv: pd.DataFrame) -> None:
    ui.section("Accuracy by group of plates", "Each group is scored separately, in cross-validation on the training plates "
               "and on the held-out test plates. Lines are 95% intervals.")
    seg = st.segmented_control("Group plates by", SEGMENTS, default="Setting frequency", key="sw_segment", required=True)
    d = sl[sl.segment == seg]
    order = cv[cv.segment == seg].sort_values("accuracy", ascending=False).value.tolist()
    order += [v for v in d.value.unique() if v not in order]
    steel = cv[cv.segment == "Steel type"]
    overall = float((steel.accuracy * steel.n).sum() / steel.n.sum())
    dom = alt.Scale(domain=[0.3, 1])
    base = alt.Chart(d).encode(
        y=alt.Y("value:N", sort=order, title=None, axis=alt.Axis(grid=False, ticks=False, domain=False)),
        yOffset=alt.YOffset("source:N", sort=["Cross-validation", "Test"]),
        color=alt.Color("source:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Cross-validation", "Test"], range=[T.STEEL, T.ORANGE])),
        tooltip=[alt.Tooltip("value:N", title=seg), alt.Tooltip("source:N", title="Data"), alt.Tooltip("n:Q", title="Plates"),
                 alt.Tooltip("accuracy:Q", title="Accuracy", format=".1%"), alt.Tooltip("acc_low:Q", title="95% low", format=".1%"),
                 alt.Tooltip("acc_high:Q", title="95% high", format=".1%"), alt.Tooltip("macro_f1:Q", title="Macro-F1", format=".3f"),
                 alt.Tooltip("main_fault:N", title="Most common fault")])
    rule = alt.Chart(pd.DataFrame({"x": [overall]})).mark_rule(color=T.MUTED, strokeDash=[5, 5]).encode(x=alt.X("x:Q", scale=dom))
    lines = base.mark_rule(strokeWidth=2).encode(x=alt.X("acc_low:Q", scale=dom), x2="acc_high:Q")
    pts = base.mark_point(filled=True, size=90).encode(
        x=alt.X("accuracy:Q", title="Share of plates classified correctly", scale=dom, axis=alt.Axis(format=".0%", tickCount=8)))
    st.altair_chart(_style((rule + lines + pts).properties(height=62 * len(order) + 20)), width="stretch", theme=None)
    st.caption(f"Grouped by {HELP[seg]}. The dashed line is the overall cross-validation accuracy ({overall:.1%}). "
               "Cross-validation counts each training plate once (three repeats pooled).")


def _lists(cv: pd.DataFrame) -> None:
    g = cv[(cv.n >= 50) & (cv.segment != "Model confidence")]
    left, right = st.columns(2, gap="large")
    for col, title, rows in ((left, "Where it is strong", g.sort_values("accuracy", ascending=False).head(5)),
                             (right, "Where it is weak", g.sort_values("accuracy").head(5))):
        with col:
            ui.subhead(title)
            ui.facts([(f"{r.segment}: {r.value}", f"{r.accuracy:.0%} correct, {r.n:,} plates") for r in rows.itertuples()])
    ui.note("The strong groups are dominated by faults with a clear measurement signature, such as large, wide K Scatch "
            "defects near the strip edge on thin plates. The weak groups are dominated by Other Faults and Bumps, which overlap "
            "in every measurement, and by production settings the model has rarely or never seen.")


def _recall() -> None:
    ui.section("Recall by fault and plate thickness", "Cross-validation. Missing cells have fewer than 5 plates of that fault at that thickness.")
    rec = _csv("07_slices_class_recall.csv").query("segment == 'Plate thickness'")
    bands = ["≤40", "41-60", "61-80", "81-100", "101-150", ">150"]
    wide = rec.pivot(index="value", columns="fault", values="recall").reindex(index=bands)
    wide = wide[[c for c in pd.Series(ORDER).str.replace(" ", "_") if c in wide.columns]]
    wide.columns = [nice(c) for c in wide.columns]
    label = wide.map(lambda v: "–" if pd.isna(v) else f"{v:.0%}")
    st.altair_chart(heatmap(wide.fillna(0), "Thickness", "Share found", ".0%", bands, "Fault", label, 40), width="stretch", theme=None)


def _mistakes() -> None:
    ui.section("The most common mistakes", "Cross-validation, plates per repeat, with the model's mean confidence when it made them.")
    cf = _csv("07_confusions.csv").head(8)
    st.dataframe(pd.DataFrame({"True fault": cf.true.map(nice), "Predicted as": cf.pred.map(nice), "Plates": cf.n.round(0).astype(int),
                               "Mean confidence": cf.mean_confidence.map(lambda v: f"{v:.0%}")}), hide_index=True, width="stretch")
    st.caption("Most mistakes are made with low confidence (around 55 to 65%), which is why the review threshold catches many of them.")


def render(art, threshold: float) -> None:
    sl = _csv("07_slices.csv").copy()
    sl["source"] = sl.source.str.startswith("cross").map({True: "Cross-validation", False: "Test"})
    cv = sl[sl.source == "Cross-validation"]
    conf = cv[cv.segment == "Model confidence"].set_index("value")
    g = cv[(cv.n >= 50) & (cv.segment != "Model confidence")].sort_values("accuracy")
    ui.page_header("Strengths & weaknesses", "Where the model can be trusted and where a plate should go to an inspector.")
    ui.stats([(f"{conf.accuracy['≥90%']:.1%}", f"correct when confidence ≥ 90% ({conf.n['≥90%']:,} plates)"),
              (f"{conf.accuracy['40-60%']:.1%}", "correct when confidence is 40-60%"),
              (f"{g.iloc[-1].accuracy:.1%}", f"strongest: {g.iloc[-1].segment.lower()} {g.iloc[-1].value}"),
              (f"{g.iloc[0].accuracy:.1%}", f"weakest: {g.iloc[0].segment.lower()} {g.iloc[0].value}")], highlight=0)
    _by_group(sl, cv)
    _lists(cv)
    _recall()
    _mistakes()
