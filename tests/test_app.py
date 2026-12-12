"""Phase 7 tests: inference layer (validation, prediction, explanation, scope) and the Streamlit app itself."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from steel_defects import config as C, inference as I  # noqa: E402

SAMPLE = pd.read_csv(ROOT / "data" / "sample" / "sample_batch.csv")


@pytest.fixture(scope="module")
def art():
    return I.load_artifacts()


@pytest.fixture
def good():
    return SAMPLE[C.FEATURES].head(5).copy()


# ---------------------------------------------------------------- artifacts and saved model
def test_model_file_matches_model_card(art):
    import hashlib
    assert hashlib.sha256((I.MODEL_DIR / I.MODEL_FILE).read_bytes()).hexdigest() == art.card["sha256"]
    assert list(art.model.classes_) == sorted(C.TARGETS)
    assert len(art.known_settings) == 218                       # settings seen in the 1,552 training rows


def test_saved_model_reproduces_phase6_test_predictions(art):
    """The deployed file gives exactly the probabilities that were reported in Phase 6 (no silent drift)."""
    from steel_defects import data
    pred6 = pd.read_csv(ROOT / "reports" / "experiments" / "06_test_predictions.csv").query("model == 'lgbm'")
    _, test = data.train_test_frames(data.load_dataset())
    sub = test.loc[pred6.row_id.head(40), C.FEATURES]
    p = I.predict(art, sub)
    np.testing.assert_allclose(p[[f"p_{c}" for c in I.CLASSES]].values,
                               pred6.head(40)[[f"p_{c}" for c in I.CLASSES]].values, atol=1e-9)


# ---------------------------------------------------------------- validation
def test_valid_rows_pass(art, good):
    v = I.validate(good, art.ranges)
    assert v.ok and len(v.clean) == 5 and len(v.errors) == 0


def test_missing_column_is_schema_error(good):
    v = I.validate(good.drop(columns=["Pixels_Areas"]))
    assert not v.ok and "Pixels_Areas" in v.schema_errors[0]


def test_empty_input_rejected():
    assert not I.validate(pd.DataFrame(columns=C.FEATURES)).ok


@pytest.mark.parametrize("col,value,expected", [
    ("Pixels_Areas", "abc", "not a number"),
    ("Pixels_Areas", np.nan, "missing value"),
    ("TypeOfSteel_A300", 2, "must be 0 or 1"),
    ("Edges_Index", 1.7, "between 0 and 1"),
    ("Minimum_of_Luminosity", 300, "minimum luminosity above maximum"),
    ("Steel_Plate_Thickness", -40, "thickness must be positive"),
])
def test_bad_values_reject_only_that_row(good, col, value, expected):
    bad = good.astype(object)
    bad.loc[bad.index[1], col] = value
    v = I.validate(bad)
    assert v.ok and len(v.clean) == 4                           # other rows still predicted
    assert (v.errors["row"] == bad.index[1]).all()
    assert v.errors["message"].str.contains(expected).any()


def test_both_steel_types_flagged(good):
    bad = good.copy(); bad.loc[bad.index[0], ["TypeOfSteel_A300", "TypeOfSteel_A400"]] = 1
    assert "exactly one steel type" in I.validate(bad).errors["message"].iloc[0]


def test_inconsistent_derived_value_is_warning_not_error(art, good):
    w = good.copy(); w.loc[w.index[0], "LogOfAreas"] += 0.5
    v = I.validate(w, art.ranges)
    assert len(v.clean) == 5 and v.warnings["column"].eq("LogOfAreas").any()


def test_out_of_training_range_warning(art, good):
    w = good.copy(); w.loc[w.index[0], "Pixels_Areas"] = 10 ** 7
    v = I.validate(w, art.ranges)
    assert v.warnings["message"].str.contains("outside the training range").any()


def test_extra_columns_and_whitespace_headers_are_tolerated(good):
    g = good.copy(); g.insert(0, "plate_id", list("abcde")); g.columns = [f" {c} " for c in g.columns]
    assert I.validate(g).ok


# ---------------------------------------------------------------- prediction and routing
def test_prediction_is_a_distribution(art, good):
    p = I.predict(art, good)
    probs = p[[f"p_{c}" for c in I.CLASSES]].values
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)
    assert (p.predicted_fault == pd.Series(np.array(I.CLASSES)[probs.argmax(1)], index=p.index)).all()
    assert (p.confidence >= p.runner_up_prob).all()


def test_threshold_routing(art, good):
    lo = I.predict(art, good, review_threshold=0.0)
    hi = I.predict(art, good, review_threshold=1.01)
    assert (lo.decision[lo.known_setting] == "auto-sort").all()
    assert (hi.decision == "send to inspector").all()


def test_unseen_setting_is_always_reviewed(art, good):
    g = good.copy(); g["Steel_Plate_Thickness"] = 123.0          # no training plate has this thickness
    p = I.predict(art, g, review_threshold=0.0)
    assert (~p.known_setting).all() and (p.decision == "send to inspector").all()


def test_explanation_shape_and_determinism(art, good):
    """One finite contribution per model feature (23), identical on repeat (additivity is checked in NB06)."""
    e = I.explain(art, good.head(3), "Pastry")
    assert e.shape == (3, 23) and np.isfinite(e.values).all()
    e2 = I.explain(art, good.head(3), "Pastry")
    np.testing.assert_allclose(e.values, e2.values)              # deterministic


# ---------------------------------------------------------------- the Streamlit app end to end
@pytest.fixture(scope="module")
def app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180)


def test_app_pages_render_without_exceptions(app):
    at = app.run()
    assert not at.exception
    for page in ("Batch inspection", "Model and limitations", "Single plate"):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page


def test_app_single_plate_prediction(app):
    at = app.run()
    at.sidebar.radio[0].set_value("Single plate").run()
    at.selectbox[0].set_value("P001").run()
    at.button[0].click().run()
    assert not at.exception
    labels = {m.label: m.value for m in at.metric}
    assert labels["Predicted fault"].replace(" ", "_") in C.TARGETS


def test_app_result_survives_changing_the_explained_class(app):
    """Regression test: choosing another class to explain must not clear the prediction (found while recording the demo)."""
    at = app.run()
    at.sidebar.radio[0].set_value("Single plate").run()
    at.selectbox[0].set_value("P003").run()
    at.button[0].click().run()
    before = {m.label: m.value for m in at.metric}
    explain = next(s for s in at.selectbox if s.label == "Explain the score of")
    explain.set_value("Bumps").run()
    assert not at.exception
    after = {m.label: m.value for m in at.metric}
    assert after == before and after["Predicted fault"] == "Stains"
    # choosing another example plate clears the old result until Classify is pressed again
    at.selectbox[0].set_value("P014").run()
    assert "Predicted fault" not in {m.label for m in at.metric}


def test_app_batch_counts_add_up(app):
    at = app.run()
    at.sidebar.radio[0].set_value("Batch inspection").run()
    m = {x.label: int(x.value) for x in at.metric if x.label in ("Plates predicted", "Auto-sorted", "For inspector")}
    assert m["Plates predicted"] == len(SAMPLE) == m["Auto-sorted"] + m["For inspector"]
