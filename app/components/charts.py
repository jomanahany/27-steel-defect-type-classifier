"""Altair charts of SteelVision AI (dark theme, interactive tooltips).

Colour rules: orange = the deployed model, the selected fault, or a push toward it; blue = the comparison, or a push
away; grey = everything else. Heatmaps use one ramp from the panel colour to orange.
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from components import theme as T
from components.data import nice
from steel_defects import inference as I

ORDER = [nice(c) for c in I.CLASSES]
_RAMP = alt.Scale(range=T.RAMP, interpolate="rgb", domainMin=0)


def _style(ch: alt.TopLevelMixin) -> alt.TopLevelMixin:
    return (ch.configure(background="transparent", font="Source Sans, Segoe UI, sans-serif", padding={"left": 4, "right": 12, "top": 6, "bottom": 4})
            .configure_view(stroke=None)
            .configure_axis(labelColor=T.SILVER, titleColor=T.MUTED, gridColor="#232A32", domainColor=T.LINE, tickColor=T.LINE,
                            labelFontSize=13, titleFontSize=13, titleFontWeight="normal", labelLimit=260, titlePadding=10)
            .configure_legend(labelColor=T.SILVER, titleColor=T.MUTED, labelFontSize=13, titleFontSize=13, titleFontWeight="normal",
                              symbolType="square", labelLimit=300,
                              columns=alt.ExprRef("width < 330 ? 1 : 0"))
            .configure_header(labelColor=T.SILVER, labelFontSize=13, title=None))


def _axis(v: pd.Series, log: bool) -> alt.Axis:
    """Value axis: powers of ten on a log scale, plain numbers otherwise."""
    if log:
        lo, hi = int(np.floor(np.log10(v.min()))), int(np.ceil(np.log10(v.max())))
        return alt.Axis(values=[10 ** k for k in range(lo, hi + 1)], format="~s" if lo >= 0 else "~g")
    return alt.Axis(tickCount=6, format="~s" if v.max() > 9999 else ",.6~g")


def _y(field: str, sort: list, **kw) -> alt.Y:
    return alt.Y(field, sort=sort, title=None, scale=alt.Scale(paddingInner=0.3), axis=alt.Axis(grid=False, ticks=False, domain=False, **kw))


# ----------------------------------------------------------------------------- explanations
def shap_bars(contrib: pd.Series, values: pd.Series, target: str, top: int = 10, limit: float | None = None) -> alt.Chart:
    """Largest contributions of one plate toward / away from `target` (tempered log-odds)."""
    t = nice(target)
    s = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:top])
    d = pd.DataFrame({"feature": s.index, "contribution": s.values, "value": values.reindex(s.index).values})
    d["direction"] = np.where(d["contribution"] > 0, f"toward {t}", f"away from {t}")
    d["label"] = [f"{nice(f)} = {v:,.6g}" for f, v in zip(d.feature, d.value)]
    x = alt.X("contribution:Q", title="Contribution (log-odds)", axis=alt.Axis(tickCount=4),
              scale=alt.Scale(domain=[-limit, limit]) if limit else alt.Undefined)
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=3).encode(
        y=_y("label:N", list(d.label)), x=x,
        color=alt.Color("direction:N", scale=alt.Scale(domain=[f"toward {t}", f"away from {t}"], range=[T.ORANGE, T.BLUE]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("feature:N", title="Measurement"), alt.Tooltip("value:Q", format=".4g", title="Value"),
                 alt.Tooltip("contribution:Q", format="+.3f", title="Contribution")])
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=T.STEEL).encode(x="z:Q")
    return _style((bars + zero).properties(height=alt.Step(28)))


def importance_bars(imp: pd.Series, setting_keys: list[str], top: int) -> alt.Chart:
    s = imp.sort_values(ascending=False).head(top)
    kinds = ["Defect measurement", "Production setting"]
    d = pd.DataFrame({"feature": [nice(f) for f in s.index], "importance": s.values,
                      "kind": [kinds[1] if f in setting_keys else kinds[0] for f in s.index]})
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=3).encode(
        y=_y("feature:N", list(d.feature)), x=alt.X("importance:Q", title="Mean |SHAP| (log-odds)", axis=alt.Axis(tickCount=4)),
        color=alt.Color("kind:N", scale=alt.Scale(domain=kinds, range=[T.ORANGE, T.BLUE]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("feature:N", title="Measurement"), alt.Tooltip("kind:N", title="Type"), alt.Tooltip("importance:Q", format=".3f", title="Mean |SHAP|")])
    return _style(bars.properties(height=alt.Step(27)))


def heatmap(wide: pd.DataFrame, row_title: str, value_title: str, fmt: str, row_order: list[str],
            x_title: str | None = None, label: pd.DataFrame | None = None, height: int = 34) -> alt.Chart:
    """Rows x faults heatmap with printed values. `label` optionally replaces the printed numbers."""
    d = wide.rename_axis("row").reset_index().melt("row", var_name="col", value_name="value")
    d["label"] = (label.rename_axis("row").reset_index().melt("row", value_name="v")["v"] if label is not None
                  else d["value"].map(lambda v: format(v, fmt)))
    narrow = "width < 470"  # phones: turn the column labels upright
    enc = dict(x=alt.X("col:N", sort=list(wide.columns), title=x_title, axis=alt.Axis(
                   orient="top", domain=False, ticks=False, grid=False, labelLimit=90, labelOverlap=False, labelPadding=6,
                   labelAngle=alt.ExprRef(f"{narrow} ? -90 : 0"), labelAlign=alt.ExprRef(f"{narrow} ? 'left' : 'center'"),
                   labelBaseline=alt.ExprRef(f"{narrow} ? 'middle' : 'bottom'"))),
               y=alt.Y("row:N", sort=row_order, title=None, axis=alt.Axis(domain=False, ticks=False, grid=False)))
    rect = alt.Chart(d).mark_rect(stroke=T.PANEL, strokeWidth=2, cornerRadius=2).encode(
        **enc, color=alt.Color("value:Q", scale=_RAMP, legend=None),
        tooltip=[alt.Tooltip("row:N", title=row_title), alt.Tooltip("col:N", title=x_title or "Fault"), alt.Tooltip("label:N", title=value_title)])
    text = alt.Chart(d).mark_text(fontSize=13).encode(
        **enc, text="label:N", color=alt.condition(alt.datum.value > 0.68 * float(wide.max().max()), alt.value("#0B0D10"), alt.value(T.SILVER)))
    return _style((rect + text).properties(height=alt.Step(height)))


def dependence(values: pd.Series, shap: np.ndarray, truth: pd.Series, feature: str, target: str) -> alt.Chart:
    """Measurement value against its SHAP contribution for every test plate."""
    t = nice(target)
    groups = [f"true {t}", "other plates"]
    d = pd.DataFrame({"value": values.values, "shap": shap, "truth": truth.map(nice).values})
    d["group"] = np.where(truth.values == target, *groups)
    d = d.sort_values("group")
    pos = d["value"].min() > 0 and d["value"].max() / max(d["value"].min(), 1e-9) > 100
    pts = alt.Chart(d).mark_circle(size=52, stroke=T.PANEL, strokeWidth=0.6).encode(
        x=alt.X("value:Q", title=nice(feature) + (" (log scale)" if pos else ""), scale=alt.Scale(type="log" if pos else "linear", zero=False, nice=True), axis=_axis(d["value"], pos)),
        y=alt.Y("shap:Q", title=f"Contribution to the {t} score"),
        color=alt.Color("group:N", scale=alt.Scale(domain=groups, range=[T.ORANGE, T.STEEL]), legend=alt.Legend(orient="bottom", title=None, symbolType="circle")),
        opacity=alt.Opacity("group:N", scale=alt.Scale(domain=groups, range=[0.95, 0.4]), legend=None),
        tooltip=[alt.Tooltip("value:Q", title=nice(feature), format=",.5~g"), alt.Tooltip("shap:Q", title="Contribution", format="+.3f"), alt.Tooltip("truth:N", title="True fault")])
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=T.STEEL, strokeDash=[3, 3]).encode(y="z:Q")
    return _style((zero + pts).properties(height=360))


# ----------------------------------------------------------------------------- performance
def model_comparison(d: pd.DataFrame) -> alt.Chart:
    """columns: model, cv, test, lo, hi"""
    order = list(d.model)
    base = alt.Chart(d).encode(y=_y("model:N", order))
    x = alt.Scale(domain=[0.65, 0.87])
    tip = [alt.Tooltip("model:N", title="Model"), alt.Tooltip("test:Q", format=".3f", title="Test macro-F1"), alt.Tooltip("lo:Q", format=".3f", title="95% CI from"),
           alt.Tooltip("hi:Q", format=".3f", title="95% CI to"), alt.Tooltip("cv:Q", format=".3f", title="Cross-validation")]
    ci = base.mark_rule(strokeWidth=3, color=T.ORANGE, opacity=0.55).encode(x=alt.X("lo:Q", scale=x, title="Macro-F1", axis=alt.Axis(values=[0.65, 0.70, 0.75, 0.80, 0.85], format=".2f")), x2="hi:Q", tooltip=tip)
    long = d.melt("model", ["test", "cv"], var_name="k", value_name="v")
    long["kind"] = long.k.map({"test": "Test (bar: 95% interval)", "cv": "Cross-validation"})
    pts = alt.Chart(long).mark_point(size=150, filled=True, opacity=1, stroke=T.PANEL, strokeWidth=1.5).encode(
        y=_y("model:N", order), x=alt.X("v:Q", scale=x),
        color=alt.Color("kind:N", scale=alt.Scale(domain=["Test (bar: 95% interval)", "Cross-validation"], range=[T.ORANGE, T.BLUE]), legend=alt.Legend(orient="bottom", title=None, symbolType="circle")),
        shape=alt.Shape("k:N", scale=alt.Scale(domain=["test", "cv"], range=["circle", "diamond"]), legend=None),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("kind:N", title="Score"), alt.Tooltip("v:Q", format=".3f", title="Macro-F1")])
    return _style((ci + pts).properties(height=alt.Step(52)))


def per_class(d: pd.DataFrame) -> alt.Chart:
    """columns: fault, f1, lo, hi, support, precision, recall"""
    order = list(d.sort_values("f1", ascending=False).fault)
    tip = [alt.Tooltip("fault:N", title="Fault"), alt.Tooltip("f1:Q", format=".3f", title="F1"), alt.Tooltip("ci:N", title="95% interval"), alt.Tooltip("precision:Q", format=".3f", title="Precision"),
           alt.Tooltip("recall:Q", format=".3f", title="Recall"), alt.Tooltip("support:Q", title="Test plates")]
    base = alt.Chart(d).encode(y=_y("fault:N", order), tooltip=tip)
    x = alt.Scale(domain=[0.4, 1.0])
    rule = base.mark_rule(strokeWidth=3, color=T.ORANGE, opacity=0.5).encode(x=alt.X("lo:Q", scale=x, title="F1 on the test plates, with 95% interval", axis=alt.Axis(values=[0.4, 0.6, 0.8, 1.0], format=".1f")), x2="hi:Q")
    dot = base.mark_circle(size=170, color=T.ORANGE, opacity=1, stroke=T.PANEL, strokeWidth=1.5).encode(x=alt.X("f1:Q", scale=x))
    txt = base.mark_text(dy=-15, color=T.TEXT, fontSize=13).encode(x=alt.X("f1:Q", scale=x), text=alt.Text("f1:Q", format=".2f"))
    return _style((rule + dot + txt).properties(height=alt.Step(44)))


def reliability(bins: pd.DataFrame, other: str | None, names: dict) -> alt.Chart:
    keys = ["lgbm"] + ([other] if other else [])
    d = bins[bins.model.isin(keys) & (bins.n >= 5)].copy()
    d["name"] = d.model.map(names)
    dom = [names[k] for k in keys]
    sc = alt.Scale(domain=[0.3, 1.0])
    diag = alt.Chart(pd.DataFrame({"a": [0.3, 1.0]})).mark_line(color=T.STEEL, strokeDash=[5, 4]).encode(x=alt.X("a:Q", scale=sc, title="Stated confidence", axis=alt.Axis(values=[0.4, 0.6, 0.8, 1.0], format="%")), y=alt.Y("a:Q", scale=sc, title="Share that was correct", axis=alt.Axis(values=[0.4, 0.6, 0.8, 1.0], format="%")))
    enc = dict(x=alt.X("confidence:Q", scale=sc), y=alt.Y("accuracy:Q", scale=sc),
               color=alt.Color("name:N", scale=alt.Scale(domain=dom, range=[T.ORANGE, T.BLUE][:len(dom)]), legend=alt.Legend(orient="bottom", title=None, symbolType="circle")))
    line = alt.Chart(d).mark_line(strokeWidth=2).encode(**enc)
    pts = alt.Chart(d).mark_circle(opacity=1, stroke=T.PANEL, strokeWidth=1.5).encode(
        **enc, size=alt.Size("n:Q", scale=alt.Scale(range=[60, 420]), legend=None),
        tooltip=[alt.Tooltip("name:N", title="Model"), alt.Tooltip("confidence:Q", format=".2f", title="Stated confidence"), alt.Tooltip("accuracy:Q", format=".2f", title="Correct"), alt.Tooltip("n:Q", title="Plates")])
    return _style((diag + line + pts).properties(height=360))


def selective(d: pd.DataFrame, threshold: float) -> alt.Chart:
    """Coverage and accuracy of the auto-sorted plates against the review threshold (cross-validation)."""
    names = {"accuracy_auto": "Accuracy of auto-sorted plates", "coverage": "Share of plates auto-sorted"}
    long = d.melt("threshold", list(names), var_name="k", value_name="v")
    long["name"] = long.k.map(names)
    base = alt.Chart(long).encode(x=alt.X("threshold:Q", title="Review threshold", axis=alt.Axis(tickCount=7)), y=alt.Y("v:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                                  color=alt.Color("name:N", scale=alt.Scale(domain=list(names.values()), range=[T.ORANGE, T.BLUE]), legend=alt.Legend(orient="bottom", title=None, symbolType="circle")))
    pts = base.mark_circle(size=60, opacity=1).encode(tooltip=[alt.Tooltip("name:N", title="Measure"), alt.Tooltip("threshold:Q", format=".2f", title="Threshold"), alt.Tooltip("v:Q", format=".1%", title="Value")])
    rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(strokeDash=[5, 4], color=T.TEXT, opacity=0.6).encode(x="t:Q", tooltip=[alt.Tooltip("t:Q", format=".2f", title="Your threshold")])
    return _style((base.mark_line(strokeWidth=2) + pts + rule).properties(height=360))


# ----------------------------------------------------------------------------- data set and batches
def count_bars(d: pd.DataFrame) -> alt.Chart:
    """columns: fault, count, percent"""
    d = d.assign(label=[f"{c:,} ({p:.1f}%)" for c, p in zip(d["count"], d["percent"])])
    base = alt.Chart(d).encode(y=_y("fault:N", list(d.fault)), x=alt.X("count:Q", title="Plates", scale=alt.Scale(domain=[0, d["count"].max() * 1.4]), axis=alt.Axis(tickCount=4)),
                               tooltip=[alt.Tooltip("fault:N", title="Fault"), alt.Tooltip("count:Q", format=",", title="Plates"), alt.Tooltip("percent:Q", format=".1f", title="Share (%)")])
    return _style((base.mark_bar(cornerRadiusEnd=3, color=T.ORANGE) + base.mark_text(align="left", dx=6, color=T.SILVER, fontSize=13).encode(text="label:N")).properties(height=alt.Step(34)))


def steel_type(d: pd.DataFrame) -> alt.Chart:
    long = d.rename_axis("fault").reset_index().melt("fault", var_name="steel", value_name="plates")
    long["fault"] = long.fault.map(nice)
    return _style(alt.Chart(long).mark_bar(stroke=T.PANEL, strokeWidth=2).encode(
        y=_y("fault:N", ORDER), x=alt.X("plates:Q", stack="normalize", title="Share of plates", axis=alt.Axis(format="%", tickCount=5)),
        color=alt.Color("steel:N", scale=alt.Scale(domain=["A300", "A400"], range=[T.ORANGE, T.BLUE]), legend=alt.Legend(orient="bottom", title="Steel type")),
        tooltip=[alt.Tooltip("fault:N", title="Fault"), alt.Tooltip("steel:N", title="Steel type"), alt.Tooltip("plates:Q", title="Plates")]).properties(height=alt.Step(34)))


def spread(d: pd.DataFrame, feature: str, log: bool, highlight: str | None) -> alt.Chart:
    """Interquartile box and median of one measurement per fault."""
    q = d.groupby("Fault")[feature].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()
    q.columns = ["p5", "q1", "median", "q3", "p95"]
    q = q.reset_index(); q["fault"] = q.Fault.map(nice)
    sc = alt.Scale(type="log" if log else "linear", zero=False, nice=True)
    fmt = ",.4~g"
    tip = [alt.Tooltip("fault:N", title="Fault")] + [alt.Tooltip(f"{c}:Q", format=fmt, title=t) for c, t in
                                                  (("p5", "5th percentile"), ("q1", "Lower quartile"), ("median", "Median"), ("q3", "Upper quartile"), ("p95", "95th percentile"))]
    col = alt.condition(alt.datum.fault == nice(highlight), alt.value(T.ORANGE), alt.value(T.STEEL)) if highlight else alt.value(T.ORANGE)
    base = alt.Chart(q).encode(y=_y("fault:N", ORDER), tooltip=tip, color=col)
    ax = _axis(d[feature], log)
    rng = base.mark_rule(strokeWidth=2, opacity=0.7).encode(x=alt.X("p5:Q", scale=sc, title=nice(feature) + (" (log scale)" if log else ""), axis=ax), x2="p95:Q")
    box = base.mark_bar(height=18, cornerRadius=2, opacity=0.85).encode(x=alt.X("q1:Q", scale=sc), x2="q3:Q")
    med = alt.Chart(q).mark_tick(color=T.TEXT, thickness=3, size=26).encode(y=_y("fault:N", ORDER), x=alt.X("median:Q", scale=sc), tooltip=tip)
    return _style((rng + box + med).properties(height=alt.Step(42)))


def class_counts(pred: pd.DataFrame) -> alt.Chart:
    """Predicted faults of a batch, split by routing decision."""
    d = pred.groupby(["predicted_fault", "decision"]).size().rename("plates").reset_index()
    d["fault"] = d.predicted_fault.map(nice)
    return _style(alt.Chart(d).mark_bar(cornerRadiusEnd=3, stroke=T.PANEL, strokeWidth=2).encode(
        y=_y("fault:N", ORDER), x=alt.X("plates:Q", title="Plates", stack="zero", axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("decision:N", scale=alt.Scale(domain=["auto-sort", "send to inspector"], range=[T.ORANGE, T.BLUE]), legend=alt.Legend(orient="bottom", title=None)),
        order=alt.Order("decision:N"), tooltip=[alt.Tooltip("fault:N", title="Fault"), alt.Tooltip("decision:N", title="Decision"), alt.Tooltip("plates:Q", title="Plates")],
    ).properties(height=alt.Step(34)))
