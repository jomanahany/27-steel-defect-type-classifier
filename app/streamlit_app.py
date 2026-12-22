"""SteelVision AI: steel defect classification and quality-control app (Project 27).

Run locally:   .venv\\Scripts\\streamlit run app/streamlit_app.py
The app loads the saved, calibrated pipeline from models/ and never retrains.

This file only sets up the page, the sidebar and the routing. Each page lives in views/, shared interface
pieces, charts, styling and cached data access in components/, and the stylesheet in assets/style.css.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "app"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from components import data, theme, ui  # noqa: E402
from steel_defects import inference as I  # noqa: E402
from views import batch, compare, home, insights, performance, quality, strengths, studio  # noqa: E402

st.set_page_config(page_title="SteelVision AI", page_icon=":material/layers:", layout="wide")
theme.inject()

# page id -> (icon, label, render function)
PAGES = {
    "Home": ("home", "Overview", home.render),
    "Single plate": ("biotech", "Prediction studio", studio.render),
    "Batch inspection": ("table_rows", "Batch queue", batch.render),
    "AI insights": ("neurology", "AI insights", insights.render),
    "Model and limitations": ("speed", "Model performance", performance.render),
    "Model comparison": ("leaderboard", "Model comparison", compare.render),
    "Strengths and weaknesses": ("rule", "Strengths & weaknesses", strengths.render),
    "Quality insights": ("factory", "Quality insights", quality.render),
}

art = data.artifacts()
with st.sidebar:
    ui.brand()
    with st.container(key="nav"):
        page = st.radio("Page", list(PAGES), key="page", label_visibility="collapsed",
                        format_func=lambda k: f":material/{PAGES[k][0]}: {PAGES[k][1]}")
    threshold = st.slider("Review threshold (confidence)", 0.30, 0.95, I.DEFAULT_REVIEW_THRESHOLD, 0.05,
                          help="Predictions below this confidence are sent to a human inspector. "
                               "0.60 sorted about 79 % of test plates automatically at 87 % accuracy.")
    st.html(f'<div class="sv-side"><b>Model</b><br>Tuned LightGBM with temperature scaling<br>'
            f'Test macro-F1 {data.headline()["f1"]:.3f}<br>File sha256 {art.card["sha256"][:10]}…<br><br>'
            "Decision support only. The inspector has the final say.</div>")

# Every page has its own slot. The slots of inactive pages are hidden by the stylesheet, so content of the page
# being left never shows between the sections of the page being opened.
slots = {k: st.container(key=f"{'on' if k == page else 'off'}_{k.lower().replace(' ', '_')}") for k in PAGES}
with slots[page]:
    PAGES[page][2](art, threshold)
ui.footer()
