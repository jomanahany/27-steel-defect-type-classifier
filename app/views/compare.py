"""Model comparison: ten algorithms on identical folds, statistical ranking, single split against cross-validation,
F1 by fault, and what the model relies on. Every number is read from reports/experiments/07_* (scripts/run_extras.py)."""
from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from components import theme as T, ui
from components.charts import ORDER, _RAMP, _style
from components.data import EXPERIMENTS, nice

TRIO = {"lgbm": "LightGBM", "rf": "Random Forest", "logreg": "Logistic Regression"}


@st.cache_data(show_spinner=False)
def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(EXPERIMENTS / name)


@st.cache_data(show_spinner=False)
def _json(name: str) -> dict:
    return json.loads((EXPERIMENTS / name).read_text(encoding="utf-8"))


def _scores(s: pd.DataFrame) -> None:
    ui.section("Cross-validated scores", "Every model saw the same 15 folds (5 folds × 3 repeats) and the same 23 measurements.")
    metric = st.segmented_control("Measure", ["Macro-F1", "Accuracy", "Log loss", "ROC AUC"], default="Macro-F1",
                                  key="cmp_metric", required=True)
    col = {"Macro-F1": "macro_f1", "Accuracy": "accuracy", "Log loss": "log_loss", "ROC AUC": "roc_auc"}[metric]
    d = s[s.model != "Dummy (stratified)"].copy() if col == "log_loss" else s.copy()
    d["group"] = d.model.eq("LightGBM").map({True: "Deployed (LightGBM)", False: "Other models"})
    asc = col == "log_loss"
    order = d.sort_values(col, ascending=asc).model.tolist()
    base = alt.Chart(d).encode(
        y=alt.Y("model:N", sort=order, title=None, axis=alt.Axis(grid=False, ticks=False, domain=False)),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("description:N", title="Setup"),
                 alt.Tooltip("macro_f1:Q", title="Macro-F1", format=".3f"), alt.Tooltip("macro_f1_sd:Q", title="SD", format=".3f"),
                 alt.Tooltip("accuracy:Q", title="Accuracy", format=".3f"), alt.Tooltip("log_loss:Q", title="Log loss", format=".3f"),
                 alt.Tooltip("roc_auc:Q", title="ROC AUC", format=".3f"), alt.Tooltip("mean_rank:Q", title="Mean rank", format=".2f"),
                 alt.Tooltip("p_vs_lgbm:Q", title="p against LightGBM", format=".3f")])
    bars = base.mark_bar(size=16, cornerRadiusEnd=3).encode(
        x=alt.X(f"{col}:Q", title=f"{metric} (mean of 15 folds{', lower is better' if asc else ''})"),
        color=alt.Color("group:N", title=None, scale=alt.Scale(domain=["Deployed (LightGBM)", "Other models"], range=[T.ORANGE, T.STEEL]),
                        legend=alt.Legend(orient="top")))
    text = base.mark_text(align="left", dx=6, color=T.SILVER, fontSize=12).encode(x=f"{col}:Q", text=alt.Text(f"{col}:Q", format=".3f"))
    st.altair_chart(_style((bars + text).properties(height=34 * len(d) + 20)), width="stretch", theme=None)
    st.caption("The three main models use their tuned settings; the other seven use standard settings with class weights, "
               "so this is a broad screen, not a fully tuned contest. Log loss leaves out the dummy model, which is far off the scale.")


def _ranking(facts: dict) -> None:
    left, right = st.columns(2, gap="large")
    with left:
        ui.subhead("Statistical ranking", "Friedman test with the Nemenyi critical difference: models inside the band are not "
                   "significantly worse than the best.")
        r = pd.Series(facts["mean_ranks"]).rename_axis("model").reset_index(name="rank")
        best, cd = r["rank"].min(), facts["nemenyi_cd"]
        r["group"] = (r["rank"] <= best + cd).map({True: "Not significantly worse", False: "Significantly worse"})
        band = alt.Chart(pd.DataFrame({"a": [best], "b": [best + cd]})).mark_rect(color=T.ORANGE, opacity=.15).encode(
            x=alt.X("a:Q", scale=alt.Scale(domain=[1, 11])), x2="b:Q")
        pts = alt.Chart(r).mark_point(filled=True, size=110).encode(
            x=alt.X("rank:Q", title="Mean rank over 15 folds (1 is best)", scale=alt.Scale(domain=[1, 11])),
            y=alt.Y("model:N", sort=r.model.tolist(), title=None, axis=alt.Axis(grid=False, ticks=False, domain=False)),
            color=alt.Color("group:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Not significantly worse", "Significantly worse"], range=[T.ORANGE, T.STEEL])),
            tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("rank:Q", title="Mean rank", format=".2f")])
        st.altair_chart(_style((band + pts).properties(height=360)), width="stretch", theme=None)
    with right:
        ui.subhead("One split or cross-validation?", "Grey: 30 different random 80/20 splits. Orange: the 5 × 3 cross-validation mean.")
        h = _csv("07_holdout_vs_cv.csv")
        single = h[h.scheme == "single split"].assign(model=lambda x: x.model.map(TRIO))
        cvm = h[h.scheme == "cv fold"].groupby("model").macro_f1.mean().rename(TRIO).rename_axis("model").reset_index()
        y = alt.Y("model:N", title=None, sort=list(TRIO.values()), axis=alt.Axis(grid=False, ticks=False, domain=False))
        ticks = alt.Chart(single).mark_tick(color=T.STEEL, thickness=2, size=22).encode(
            x=alt.X("macro_f1:Q", title="Validation macro-F1", scale=alt.Scale(zero=False)), y=y,
            tooltip=[alt.Tooltip("split:Q", title="Split"), alt.Tooltip("macro_f1:Q", title="Macro-F1", format=".3f")])
        mean = alt.Chart(cvm).mark_point(shape="diamond", filled=True, size=170, color=T.ORANGE).encode(
            x="macro_f1:Q", y=y, tooltip=[alt.Tooltip("macro_f1:Q", title="Cross-validation mean", format=".3f")])
        st.altair_chart(_style((ticks + mean).properties(height=360)), width="stretch", theme=None)
        piv = single.pivot(index="split", columns="model", values="macro_f1")
        st.caption(f"One split put LightGBM anywhere from {piv['LightGBM'].min():.2f} to {piv['LightGBM'].max():.2f}, and in "
                   f"{(piv['Random Forest'] >= piv['LightGBM']).mean():.0%} of splits Random Forest looked as good. "
                   "Cross-validation averages this luck away.")


def _per_fault(s: pd.DataFrame, facts: dict) -> None:
    ui.section("F1 by fault and model")
    pc = _csv("07_benchmark_per_class.csv")
    pc = pc[pc.model != "Dummy (stratified)"]
    wide = pc.pivot(index="model", columns="fault", values="f1")[list(pd.Series(ORDER).str.replace(" ", "_"))]
    wide.columns = ORDER
    rows = [m for m in s.model if m != "Dummy (stratified)"]
    from components.charts import heatmap
    st.altair_chart(heatmap(wide.loc[rows], "Model", "F1", ".2f", rows, "Fault"), width="stretch", theme=None)
    ui.note(f"Every model finds the same faults easy and the same faults hard: the scratches and Stains score high, while Pastry, "
            f"Bumps and Other Faults stay low. The difficulty lies in the data, not in one algorithm. "
            f"{facts['all_top_wrong_share']:.0%} of training plates are misclassified by all six strongest models.")


def _reliance() -> None:
    ui.section("What the model relies on", "Two checks of the SHAP explanation, by groups of measurements.")
    left, right = st.columns(2, gap="large")
    with left:
        ui.subhead("Removed and retrained (ablation)", "Change in cross-validated macro-F1 without each group.")
        ab = _csv("07_ablation.csv")
        ab = ab[ab.config.str.startswith("without")].assign(group=lambda x: x.config.str.replace("without ", ""))
        st.altair_chart(_style(alt.Chart(ab).mark_bar(size=18, cornerRadiusEnd=3, color=T.ORANGE).encode(
            x=alt.X("diff:Q", title="Change in macro-F1"),
            y=alt.Y("group:N", sort="x", title=None, axis=alt.Axis(grid=False, ticks=False, domain=False)),
            tooltip=[alt.Tooltip("group:N", title="Group removed"), alt.Tooltip("diff:Q", title="Change", format="+.3f"),
                     alt.Tooltip("p:Q", title="p (corrected t-test)", format=".3f")]).properties(height=240)), width="stretch", theme=None)
    with right:
        ui.subhead("Shuffled (permutation importance)", "Drop in test macro-F1 of the deployed model when a group is shuffled.")
        pm = _csv("07_permutation.csv").query("kind == 'group'")
        st.altair_chart(_style(alt.Chart(pm).mark_bar(size=18, cornerRadiusEnd=3, color=T.STEEL).encode(
            x=alt.X("mean_drop:Q", title="Drop in macro-F1"),
            y=alt.Y("name:N", sort="-x", title=None, axis=alt.Axis(grid=False, ticks=False, domain=False)),
            tooltip=[alt.Tooltip("name:N", title="Group"), alt.Tooltip("mean_drop:Q", title="Drop", format=".3f"),
                     alt.Tooltip("sd_drop:Q", title="SD over 20 shuffles", format=".3f")]).properties(height=240)), width="stretch", theme=None)
    pf = _json("07_permutation_facts.json")
    ui.note(f"Permutation importance and SHAP rank the measurements alike (Spearman {pf['spearman_permutation_vs_shap']:.2f}). "
            "Removing a group and retraining costs less than shuffling it, because the retrained model can lean on correlated "
            "measurements instead. The production setting matters most in both.")


def render(art, threshold: float) -> None:
    s, facts = _csv("07_benchmark_summary.csv"), _json("07_benchmark_facts.json")
    lg = s.set_index("model").loc["LightGBM"]
    ui.page_header("Model comparison", "Ten algorithms trained and scored on exactly the same cross-validation folds of the "
                   "training plates, then ranked with statistical tests. The deployed model is LightGBM.")
    ui.stats([(str(len(s) - 1), "algorithms compared"), (f"{lg.macro_f1:.3f}", "LightGBM macro-F1"),
              (f"{lg.mean_rank:.1f}", "LightGBM mean rank"), (f"{facts['nemenyi_cd']:.1f}", "critical difference in ranks")], highlight=1)
    _scores(s)
    _ranking(facts)
    _per_fault(s, facts)
    _reliance()
