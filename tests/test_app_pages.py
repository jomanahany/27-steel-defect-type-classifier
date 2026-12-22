"""SteelVision AI pages: navigation, displayed figures against the saved results, and the controls of every page.

The displayed numbers are compared with the saved experiment tables, so a design change can never alter a metric.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from steel_defects import config as C, inference as I  # noqa: E402

TABLES = C.TABLES
SAMPLE = pd.read_csv(ROOT / "data" / "sample" / "sample_batch.csv")


@pytest.fixture
def at():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180).run()


def open_page(at, page):
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, page
    return at


def box(at, label):
    return next(s for s in at.selectbox if s.label == label)


def html(at):
    return " ".join(str(e.proto.body) for e in at.get("html"))


def metrics(at):
    return {m.label: m.value for m in at.metric}


def test_every_page_renders(at):
    pages = at.sidebar.radio[0].options
    assert len(pages) == 8
    for page in ("Home", "Single plate", "Batch inspection", "AI insights", "Model and limitations", "Model comparison",
                 "Strengths and weaknesses", "Quality insights"):
        open_page(at, page)


@pytest.mark.parametrize("label,page", [
    ("Classify a defect", "Single plate"), ("See the results", "Model and limitations"), ("Open studio", "Single plate"),
    ("Open queue", "Batch inspection"), ("Open insights", "AI insights"), ("Open results", "Model and limitations"), ("Open data", "Quality insights")])
def test_home_buttons_open_the_right_page(at, label, page):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception and at.sidebar.radio[0].value == page


def test_performance_figures_equal_the_saved_results(at):
    open_page(at, "Model and limitations")
    t = pd.read_csv(TABLES / "06_test_metrics.csv", index_col=0).loc["lgbm"]
    cv = pd.read_csv(TABLES / "05_final_candidates.csv", index_col=0).loc["lgbm"]
    body = html(at)
    for value in (cv.macro_f1, t.macro_f1, t.accuracy, t.log_loss, t.ece_top_label):
        assert f"{value:.3f}" in body
    assert (f"{cv.macro_f1:.3f}", f"{t.macro_f1:.3f}", f"{t.accuracy:.3f}") == ("0.826", "0.807", "0.781")
    table = at.dataframe[0].value
    assert table.loc["LightGBM (deployed)", "Test macro-F1 [95% CI]"].startswith("0.807")


def test_studio_shows_the_model_output(at):
    """The report shows exactly what the unchanged inference code returns."""
    art = I.load_artifacts()
    for plate in ("P003", "P014", "P028"):
        expected = I.predict(art, SAMPLE.set_index("plate_id").loc[[plate], C.FEATURES]).iloc[0]
        open_page(at, "Single plate")
        box(at, "Start from example plate").set_value(plate).run()
        at.button[0].click().run()
        assert not at.exception
        m = metrics(at)
        assert m["Predicted fault"].replace(" ", "_") == expected.predicted_fault
        assert m["Confidence"] == f"{expected.confidence:.1%}"


def test_studio_rejects_invalid_input(at):
    open_page(at, "Single plate")
    box(at, "Start from example plate").set_value("P003").run()
    next(n for n in at.number_input if n.label == "Plate thickness").set_value(-40.0)
    at.button[0].click().run()
    assert not at.exception
    assert "Predicted fault" not in metrics(at)
    assert at.error


def test_studio_sends_unseen_setting_to_inspector(at):
    open_page(at, "Single plate")
    box(at, "Start from example plate").set_value("P003").run()
    next(n for n in at.number_input if n.label == "Plate thickness").set_value(123.0)
    at.button[0].click().run()
    assert not at.exception and "Predicted fault" in metrics(at)
    assert "Send to inspector" in html(at)


def test_threshold_changes_the_batch_routing(at):
    open_page(at, "Batch inspection")
    before = int(metrics(at)["For inspector"])
    at.sidebar.slider[0].set_value(0.95).run()
    assert not at.exception
    assert int(metrics(at)["For inspector"]) > before


def test_insight_controls(at):
    open_page(at, "AI insights")
    share = pd.read_csv(TABLES / "06_shap_setting_share.csv", index_col=0)["setting_share"]
    assert metrics(at)["Share from production settings"] == f"{share['all classes']:.0%}"
    at.segmented_control(key="imp_fault").set_value("K_Scatch").run()
    assert not at.exception
    assert metrics(at)["Share from production settings"] == f"{share['K_Scatch']:.0%}"
    at.selectbox(key="dep_fault").set_value("Bumps").run()
    at.selectbox(key="cmp_plate").set_value("P003").run()
    assert not at.exception


def test_quality_controls(at):
    open_page(at, "Quality insights")
    for feature in ("Length_of_Conveyer", "Orientation_Index"):
        at.selectbox(key="qi_feature").set_value(feature).run()
        assert not at.exception
    at.selectbox(key="qi_focus").set_value("Stains").run()
    assert not at.exception


def test_extras_pages_controls(at):
    """The two extended-analysis pages switch their views without errors."""
    open_page(at, "Model comparison")
    at.get("button_group")[0].set_value("Log loss").run()
    assert not at.exception
    open_page(at, "Strengths and weaknesses")
    at.get("button_group")[0].set_value("Plate thickness").run()
    assert not at.exception and "Strengths" in html(at)
