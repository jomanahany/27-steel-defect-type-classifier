"""Quality insights: what the historical data set says about the faults (descriptive statistics, no model)."""
from __future__ import annotations

import streamlit as st

from components import charts, data, ui
from components.data import nice
from steel_defects import config as C
from steel_defects import inference as I


def render(art: I.Artifacts, threshold: float) -> None:
    ui.page_header("Industrial quality insights", "Patterns in the historical UCI data set that the model learned from. This is not live production data.")
    dist = data.table("01_class_distribution")
    all_plates = data.plates()
    train = all_plates[all_plates["split"] == "train"]
    settings = train[I.SETTING_KEYS].drop_duplicates()
    ui.stats([(f"{len(all_plates):,}", "plates recorded"), (f"{dist.loc['Other_Faults', 'percent']:.1f}%", "carry the catch-all label Other Faults"),
              (f"{dist['count'].max() / dist['count'].min():.1f}", "times more Other Faults than Dirtiness"), (str(len(settings)), "production settings in the training data")])

    ui.section("Which faults occur")
    left, right = st.columns(2, gap="large")
    with left:
        ui.subhead("Plates per fault", f"All {len(all_plates):,} plates.")
        d = dist.sort_values("count", ascending=False).rename_axis("fault").reset_index()
        d["fault"] = d.fault.map(nice)
        st.altair_chart(charts.count_bars(d), width="stretch", theme=None)
    with right:
        steel = data.table("02_steel_type_by_class")
        only = [nice(f) for f in steel.index if steel.loc[f, "A300"] == 0]
        ui.subhead("Steel type by fault", f"In the training plates, {' and '.join(only)} occur only on A400 steel.")
        st.altair_chart(charts.steel_type(steel), width="stretch", theme=None)

    ui.section("Quality indicators", f"How one measurement varies between faults, for the {len(train):,} training plates. The box spans the middle half of the plates, the line the middle 90%.")
    a, b = st.columns([1.4, 1])
    ranked = [f for f in data.table("02_class_separation_kruskal").index if f not in C.BINARY_FEATURES and f not in data.EXACT_COPIES]
    feature = a.selectbox("Measurement (best at separating faults first)", ranked, format_func=lambda f: f"{data.LABELS[f]} · {f}", key="qi_feature")
    focus = b.selectbox("Highlight a fault", [None] + I.CLASSES, format_func=lambda c: nice(c) if c else "None", key="qi_focus")
    x = train[feature]
    log = bool(x.min() > 0 and x.max() / x.min() > 100)
    st.altair_chart(charts.spread(train, feature, log, focus), width="stretch", theme=None)

    ui.section("Fault signatures", "Median of each measurement for a fault, as a multiple of the median over all training plates. 1.0 means typical.")
    short = {"Pixels_Areas": "Area", "Sum_of_Luminosity": "Luminosity", "X_Perimeter": "Perimeter X", "Y_Perimeter": "Perimeter Y",
             "Steel_Plate_Thickness": "Thickness", "Length_of_Conveyer": "Conveyor", "Outside_X_Index": "Outside X", "Edges_Index": "Edges"}
    cols = list(short)
    ratio = (train.groupby("Fault")[cols].median() / train[cols].median()).loc[I.CLASSES]
    ratio.index, ratio.columns = [nice(c) for c in ratio.index], [short[c] for c in ratio.columns]
    # colour saturates at 4x so that K_Scatch's very large areas do not hide the other differences
    st.altair_chart(charts.heatmap(ratio.clip(upper=4), "Fault", "Times the typical value", ".1f", list(ratio.index), None,
                                   ratio.map(lambda v: f"{v:.1f}"), 40), width="stretch", theme=None)
    st.caption("Colours stop at 4 times the typical value; the printed numbers are exact.")
