"""Prediction studio: measurement console on the left, inspection report on the right."""
from __future__ import annotations

from datetime import datetime
from html import escape

import pandas as pd
import streamlit as st

from components import charts, data, ui
from components.data import EXACT_COPIES, LABELS, nice
from steel_defects import config as C
from steel_defects import inference as I

GROUPS = {
    "Geometry": ["X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum", "Pixels_Areas", "LogOfAreas",
                 "X_Perimeter", "Y_Perimeter", "Log_X_Index", "Log_Y_Index"],
    "Luminosity": ["Sum_of_Luminosity", "Luminosity_Index", "Minimum_of_Luminosity", "Maximum_of_Luminosity"],
    "Plate and line": ["Length_of_Conveyer", "Steel_Plate_Thickness", "TypeOfSteel_A300", "TypeOfSteel_A400"],
    "Shape": ["Edges_Index", "Empty_Index", "Square_Index", "Orientation_Index", "Outside_X_Index",
                      "Outside_Global_Index", "Edges_X_Index", "Edges_Y_Index", "SigmoidOfAreas"],
}
assert sorted(sum(GROUPS.values(), [])) == sorted(C.FEATURES)
NONE = "(none)"


def explanation(X_row: pd.DataFrame, pred_row: pd.Series) -> None:
    """SHAP chart for a selectable fault, with the production-setting caution. Also used by the batch page."""
    target = st.selectbox("Explain the score of", I.CLASSES, index=I.CLASSES.index(pred_row["predicted_fault"]),
                          format_func=nice, key=f"explain_{X_row.index[0]}")
    with st.spinner("Computing the explanation…"):
        contrib = data.explain(tuple(X_row[C.FEATURES].iloc[0]), target)
    st.altair_chart(charts.shap_bars(contrib, X_row.iloc[0], target), width="stretch", theme=None)
    share = contrib[[c for c in I.SETTING_KEYS if c in contrib.index]].abs().sum() / contrib.abs().sum()
    if share > 0.4:
        ui.note(f"{share:.0%} of this explanation comes from production-setting variables (conveyor length, thickness, "
                "steel type) rather than the defect itself.", "hold", "tune")
    st.caption("SHAP values of the deployed, calibrated model. They explain the model's behaviour, not physical causes; "
               "strongly correlated measurements can share or swap credit.")


def _report_file(plate: str, X: pd.DataFrame, row: pd.Series, threshold: float, n_warn: int, sha: str) -> str:
    """Self-contained, printable HTML version of the inspection report."""
    _, _, label, sentence = ui.disposition(row, threshold)
    contrib = data.explain(tuple(X[C.FEATURES].iloc[0]), row["predicted_fault"])
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:8])
    probs = row[[f"p_{c}" for c in I.CLASSES]].astype(float).sort_values(ascending=False)
    def tab(head, rows):
        return ("<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
                + "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in r) + "</tr>" for r in rows) + "</table>")
    return f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Inspection report {escape(plate)}</title>
<style>body{{font:15px/1.5 'Segoe UI',sans-serif;color:#14181E;max-width:760px;margin:2.5rem auto;padding:0 1.5rem}}
h1{{border-bottom:4px solid #F26A1B;padding-bottom:.4rem;margin-bottom:.4rem}}h2{{margin:1.6rem 0 .4rem;font-size:1.15rem}}
table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:.3rem .5rem;border-bottom:1px solid #D5DBE1}}
td:last-child,th:last-child{{text-align:right}}small{{color:#56606B}}</style>
<h1>SteelVision AI inspection report</h1>
<p>Plate: {escape(plate)}<br>Created: {datetime.now():%Y-%m-%d %H:%M}</p>
<h2>{nice(row['predicted_fault'])}, {row['confidence']:.1%} confidence</h2>
<p><b>{label}.</b> {sentence} Validation warnings: {n_warn}.</p>
<h2>Calibrated probabilities</h2>{tab(["Fault", "Probability"], [(nice(k[2:]), f"{v:.1%}") for k, v in probs.items()])}
<h2>Strongest reasons (SHAP, log-odds)</h2>{tab(["Measurement", "Value", "Contribution"], [(f, f"{X.iloc[0][f]:.6g}", f"{v:+.3f}") for f, v in top.items()])}
<h2>Measurements supplied</h2>{tab(["Measurement", "Value"], [(f, f"{X.iloc[0][f]:.8g}") for f in C.FEATURES])}
<p><small>Model: tuned LightGBM with temperature scaling, sha256 {sha}. Decision support only; the inspector has the final say.</small></p></html>"""


def _console(art: I.Artifacts) -> tuple[str, dict, bool]:
    samples = data.sample_batch()
    choice = st.selectbox("Start from example plate", [NONE] + samples["plate_id"].tolist(),
                          help="28 plates from the held-out test data. Choose (none) to start from typical values.")
    if choice != NONE:
        defaults = samples.set_index("plate_id").loc[choice, C.FEATURES].to_dict()
    else:
        defaults = samples[C.FEATURES].median().to_dict()
        defaults["TypeOfSteel_A400"] = 1 - int(defaults["TypeOfSteel_A300"])
    values = {}
    with st.form("plate"):
        for tab, cols in zip(st.tabs(list(GROUPS)), GROUPS.values()):
            with tab:
                for k, col in enumerate(cols):
                    if k % 2 == 0:  # one row per pair, so that pairs stay together on a phone
                        grid = st.columns(2)
                    lo, hi = art.ranges.loc[col, "min"], art.ranges.loc[col, "max"]
                    tip = f"Column `{col}`. Training range {lo:,.6g} to {hi:,.6g}."
                    if col in EXACT_COPIES:
                        tip += " Checked for consistency, but not used by the model (an exact copy of other columns)."
                    with grid[k % 2]:
                        if col in C.BINARY_FEATURES:
                            values[col] = st.selectbox(LABELS[col], [0, 1], index=int(defaults[col]), key=f"{choice}_{col}", help=tip,
                                                       format_func=lambda v: "Yes" if v else "No")
                        else:
                            values[col] = st.number_input(LABELS[col], value=float(defaults[col]), format="%.6g", key=f"{choice}_{col}", help=tip)
        submitted = st.form_submit_button("Classify defect", type="primary", width="stretch", icon=":material/biotech:")
    return choice, values, submitted


def render(art: I.Artifacts, threshold: float) -> None:
    ui.page_header("Defect prediction studio", "Load an example plate or enter your own measurements, then classify the defect.")
    console, result = st.columns([1, 1.35], gap="large")
    with console, st.container(key="console"):
        choice, values, submitted = _console(art)
    # Keep the last classified plate across reruns (e.g. when the explanation class is changed);
    # forget it when another example plate is chosen.
    if st.session_state.get("plate_choice") != choice:
        st.session_state.pop("plate_values", None)
        st.session_state["plate_choice"] = choice
    if submitted:
        st.session_state["plate_values"] = values
    with result:
        if "plate_values" not in st.session_state:
            st.html(f'<div class="sv-empty">{ui.icon("biotech")}<h2>No plate classified yet</h2><ol><li>Pick an example plate, or type your own values.</li>'
                    "<li>Press Classify defect.</li><li>The inspection report appears here.</li></ol></div>")
            return
        with st.spinner("Checking the measurements and classifying…"):
            v = I.validate(pd.DataFrame([st.session_state["plate_values"]]), art.ranges)
            pred = I.predict(art, v.clean, threshold) if v.ok else None
        ui.show_issues(v, single=True)
        if pred is None:
            return
        row = pred.iloc[0]
        name = choice if choice != NONE else "Manual entry"
        with st.container(key="report"):
            ui.report_header("Inspection report", f"Plate: {name}", row, threshold)
            ui.result_metrics(row, threshold)
            ui.subhead("Probability of each fault")
            ui.probability_bars(row, threshold)
            ui.subhead("Defect position across the conveyor")
            ui.position_strip(v.clean.iloc[0])
            ui.subhead("Why this prediction", "Orange pushes the plate toward the selected fault, blue away from it.")
            explanation(v.clean, row)
            st.download_button("Download report", _report_file(name, v.clean, row, threshold, len(v.warnings), art.card["sha256"]),
                               f"inspection_report_{name.replace(' ', '_')}.html", "text/html", icon=":material/download:", on_click="ignore")
