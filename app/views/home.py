"""Overview page: product identity, key figures, how a decision is made, and links to the other pages."""
from __future__ import annotations

import streamlit as st

from components import data, ui
from components.data import nice
from steel_defects import config as C
from steel_defects import inference as I

HERO_PLATE = "P004"
FEATURES = [
    ("Single plate", "biotech", "Prediction studio", "Enter the 27 measurements of one defect and get an inspection report with calibrated probabilities and the reasons behind it.", "Open studio"),
    ("Batch inspection", "table_rows", "Batch queue", "Upload a CSV. Every row is checked, classified and placed in a review queue, least certain first.", "Open queue"),
    ("AI insights", "neurology", "AI insights", "See which measurements drive each fault type, and compare the case for two faults on the same plate.", "Open insights"),
    ("Model and limitations", "speed", "Model performance", "Held-out test results with confidence intervals, confusion matrix, calibration and known limits.", "Open results"),
    ("Quality insights", "factory", "Quality insights", "Explore how faults, steel types and measurements are distributed in the historical data.", "Open data"),
]


def _go(page: str) -> None:
    st.session_state["page"] = page


def _hero(art: I.Artifacts) -> None:
    plate = data.sample_batch().set_index("plate_id").loc[HERO_PLATE, C.FEATURES].astype(float)
    row = I.predict(art, plate.to_frame().T).iloc[0]
    with st.container(key="hero"):
        left, right = st.columns([1.05, 1], gap="large", vertical_alignment="center")
        with left:
            st.html('<div class="sv-hero-copy"><h1>SteelVision <em>AI</em></h1>'
                    '<p class="lead">Intelligent steel quality control and defect intelligence</p>'
                    '<p class="body">Turn 27 surface measurements into one of seven fault types, with a confidence you can '
                    "rely on and a reason you can check. Uncertain plates go to an inspector.</p></div>")
            a, b = st.columns(2)
            a.button("Classify a defect", type="primary", width="stretch", icon=":material/biotech:", on_click=_go, args=("Single plate",))
            b.button("See the results", width="stretch", icon=":material/speed:", on_click=_go, args=("Model and limitations",))
        with right:
            st.html(
                '<div class="sv-scene"><div class="sv-plate" role="img" aria-label="Illustration of a steel plate with one measured defect">'
                '<div class="flaw"></div><div class="box"></div><div class="scan"></div>'
                f'<span class="tag a">X {plate.X_Minimum:g} to {plate.X_Maximum:g}</span>'
                f'<span class="tag b">Area {plate.Pixels_Areas:,.0f}</span>'
                f'<span class="tag c">Thickness {plate.Steel_Plate_Thickness:g}</span></div>'
                f'<div class="sv-read"><b>{nice(row["predicted_fault"])}</b><span class="pc">{row["confidence"]:.1%}</span>'
                f'<span class="bar"><i style="width:{row["confidence"]:.1%}"></i></span>'
                f"<small>Example plate {HERO_PLATE}: real measurements and the model's real output. The plate drawing is an illustration.</small></div></div>")


def render(art: I.Artifacts, threshold: float) -> None:
    h = data.headline()
    _hero(art)
    st.space("small")
    ui.stats([(f"{len(data.plates()):,}", "historical plates in the data set"), (str(len(C.FEATURES)), "measurements per defect"),
              (str(len(I.CLASSES)), "fault types"), (f"{h['f1']:.3f}", "macro-F1 on 389 held-out plates"),
              (f"{h['ece']:.3f}", "calibration error (0 is perfect)")], highlight=3)

    ui.section("From measurements to a decision", "The model works on numbers that an inspection system has already recorded. It does not look at images.")
    st.html('<ol class="sv-flow"><li><b>Check</b><span>Missing, impossible and inconsistent values are caught before the model sees them.</span></li>'
            "<li><b>Classify</b><span>Five calibrated LightGBM models each give seven probabilities; their average decides the fault type.</span></li>"
            "<li><b>Explain</b><span>SHAP shows how much each measurement pushed the score up or down.</span></li>"
            f"<li><b>Route</b><span>Below {threshold:.2f} confidence, or on an unknown production setting, the plate goes to an inspector.</span></li></ol>")

    ui.section("Explore the platform")
    for page, glyph, name, text, cta in FEATURES:
        with st.container(key=f"feat_{glyph}"):
            a, b = st.columns([5, 1.15], vertical_alignment="center")
            a.html(f'<div class="sv-feat">{ui.icon(glyph)}<b>{name}</b><span>{text}</span></div>')
            b.button(cta, key=f"go_{glyph}", width="stretch", on_click=_go, args=(page,))

    ui.section("The model behind it")
    p = art.card["params"]
    ui.facts([
        ("Algorithm", f"LightGBM gradient boosting, {p['n_estimators']} rounds, up to {p['num_leaves']} leaves per tree, learning rate {p['learning_rate']}"),
        ("Calibration", "Temperature scaling, fitted with five-fold cross-validation inside the training data"),
        ("Inputs", "27 measurements are required and checked; 23 are used, because the other four are exact copies"),
        ("Training data", f"{art.card['trained_on']} of the UCI Steel Plates Faults data set"),
        ("Chosen by", f"Cross-validated macro-F1 of {h['cv_f1']:.3f} ± {h['cv_sd']:.3f} against Random Forest and Logistic Regression"),
    ])
