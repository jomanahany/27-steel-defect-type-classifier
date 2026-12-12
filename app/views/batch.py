"""Batch queue: validate and classify a CSV, then review the least certain plates first."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from components import charts, data, ui
from components.data import nice
from steel_defects import config as C
from steel_defects import inference as I
from views.studio import explanation


def _input() -> pd.DataFrame | None:
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        up = st.file_uploader("CSV file", type=["csv"])
    with right:
        use_sample = st.toggle("Use the example batch instead", value=up is None)
        st.download_button("Download empty template", I.template().to_csv(index=False), "template.csv", "text/csv",
                           width="stretch", icon=":material/download:", on_click="ignore")
        st.download_button("Download example batch (28 plates)", data.SAMPLE.read_bytes(), "sample_batch.csv", "text/csv",
                           width="stretch", icon=":material/download:", on_click="ignore")
    if up is not None and not use_sample:
        try:
            return pd.read_csv(up)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            st.error(f"Could not read the file as CSV: {exc}", icon=":material/error:")
            return None
    return data.sample_batch() if use_sample else None


def render(art: I.Artifacts, threshold: float) -> None:
    ui.page_header("Batch inspection queue", "Upload one row per defect with the 27 measurement columns. Extra columns, such as a plate ID, are kept. "
                                             "Every row is checked before it is classified.")
    raw = _input()
    if raw is None:
        ui.note("Upload a CSV file, or switch on the example batch.", glyph="upload_file")
        return
    with st.spinner("Checking and classifying the batch…"):
        v = I.validate(raw, art.ranges)
        pred = I.predict(art, v.clean, threshold) if v.ok else None
    ui.show_issues(v)
    if pred is None:
        return
    extra = [c for c in raw.columns if c not in C.FEATURES]
    table = raw.loc[pred.index, extra].join(pred)
    table["warnings"] = table.index.map(v.warnings.groupby("row").size()).fillna(0).astype(int)
    n_auto = int((table.decision == "auto-sort").sum())
    st.space("small")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Plates predicted", len(table))
    m2.metric("Auto-sorted", n_auto)
    m3.metric("For inspector", len(table) - n_auto)
    m4.metric("Rejected rows", v.errors["row"].nunique() if len(v.errors) else 0)

    left, right = st.columns([1, 1.6], gap="large")
    with left:
        ui.subhead("Predicted faults")
        st.altair_chart(charts.class_counts(table), width="stretch", theme=None)
    queue = table.sort_values(["decision", "confidence"], ascending=[False, True])
    with right:
        ui.subhead("Review queue (least confident first)")
        show = queue[extra + ["predicted_fault", "confidence", "runner_up", "decision", "known_setting", "warnings"]].copy()
        show[["predicted_fault", "runner_up"]] = show[["predicted_fault", "runner_up"]].map(nice)
        st.dataframe(show, width="stretch", height=360, hide_index=bool(extra), column_config={
            "plate_id": "Plate", "predicted_fault": "Predicted fault", "runner_up": "Runner-up", "decision": "Decision",
            "known_setting": st.column_config.CheckboxColumn("Known setting", help="The production setting appeared in the training data."),
            "warnings": "Warnings",
            "confidence": st.column_config.ProgressColumn("Confidence", format="%.2f", min_value=0, max_value=1)})
        st.download_button("Download results (CSV)", table.to_csv(index=True, index_label="row"), "qc_results.csv", "text/csv",
                           icon=":material/download:", on_click="ignore")

    ui.section("Explain one plate", "Plates are listed in queue order.")
    labels = {i: (f"row {i}" + (f" · {table.loc[i, extra[0]]}" if extra else "") + f" · {nice(table.loc[i, 'predicted_fault'])}") for i in queue.index}
    pick = st.selectbox("Plate", list(labels), format_func=labels.get)
    with st.container(key="report"):
        row = table.loc[pick]
        ui.report_header("Inspection report", labels[pick], row, threshold)
        ui.result_metrics(row, threshold)
        a, b = st.columns([1, 1.25], gap="large")
        with a:
            ui.subhead("Probability of each fault")
            ui.probability_bars(row, threshold)
        with b:
            ui.subhead("Why this prediction", "Orange pushes the plate toward the selected fault, blue away from it.")
            explanation(v.clean.loc[[pick]], row)
