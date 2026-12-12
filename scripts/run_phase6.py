"""Phase 6: final fit, ONE-TIME test evaluation, SHAP.

Usage:  .venv\\Scripts\\python scripts\\run_phase6.py <stage> [...]
Stages (in order):
  plan  - write reports/experiments/06_evaluation_plan.json BEFORE any test row is read
  fit   - fit final + reference pipelines on all 1,552 training rows; save to models/
  test  - predict the 389 test rows ONCE; refuses to run again if predictions already exist
  shap  - SHAP values for the final model (test rows + training rows)
Nothing here selects or changes a model after the test set is seen.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)

from sklearn.calibration import CalibratedClassifierCV  # noqa: E402

from steel_defects import config as C, data, evaluation as E, models as M, validation as V  # noqa: E402

EXP = ROOT / "reports" / "experiments"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)
FS = "reduced"
SEL = json.loads((EXP / "05_selected.json").read_text())
WEIGHT = {"lgbm": "balanced", "rf": "balanced", "logreg": None}
ROLE = {"lgbm": "final", "rf": "reference", "logreg": "reference (interpretable)"}
N_BOOT, BOOT_SEED = 2000, 2027


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def calibrated(model: str) -> CalibratedClassifierCV:
    p = dict(SEL[model]["params"])
    cw = p.pop("class_weight", WEIGHT[model])
    base = M.make_pipeline(model, FS, cw, **({"subsample_freq": 1} if model == "lgbm" else {}), **p)
    return CalibratedClassifierCV(base, method="temperature", cv=V.tuning_cv(C.RANDOM_STATE), ensemble=True)


def frames():
    df = data.load_dataset()
    train, test = data.train_test_frames(df)
    return train, test


def stage_plan():
    path = EXP / "06_evaluation_plan.json"
    if path.exists():
        log("plan: exists (not overwritten)"); return
    import lightgbm, scipy, shap, sklearn
    plan = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__,
                     "shap": shap.__version__, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "final_model": "lgbm tuned (05_selected.json) + CalibratedClassifierCV(temperature, StratifiedKFold(5, seed 42), ensemble=True)",
        "references": "rf and logreg, tuned + temperature, same wrapper; reported for context only, never used to choose",
        "fit_data": "all 1,552 training rows (split_indices.csv, seed 42)",
        "test_use": "389 test rows predicted exactly once; predictions cached; the script refuses a second run",
        "primary_metric": "macro-F1 over 7 fixed labels",
        "secondary": ["accuracy", "weighted F1", "macro precision/recall", "per-class P/R/F1", "confusion matrix",
                      "log loss", "multiclass Brier", "top-label ECE", "macro OvR ROC-AUC"],
        "uncertainty": f"percentile bootstrap over test rows, {N_BOOT} resamples, seed {BOOT_SEED}; paired bootstrap for model differences",
        "comparison": "test estimate vs seed-2026 CV estimate (05_calibration_folds.csv); a test score inside the CV mean ± 2 SD is treated as consistent",
        "subgroups": "test rows whose production setting is absent from training (descriptive only; small n)",
        "selective_prediction": "confidence thresholds reported descriptively; no threshold is chosen on test data",
        "shap": "TreeExplainer on each of the 5 calibrated LightGBM sub-models (raw log-odds), multiplied by that sub-model's "
                "inverse temperature and averaged; fidelity to the calibrated probabilities is checked and reported",
    }
    path.write_text(json.dumps(plan, indent=1))
    log("plan written")


def stage_fit():
    train, _ = frames()
    X, y = train[C.FEATURES], train[C.TARGET].astype(str)
    for m in ("lgbm", "rf", "logreg"):
        out = MODELS_DIR / f"{m}_temperature.joblib"
        if out.exists():
            log(f"fit {m}: exists"); continue
        t0 = time.time()
        est = calibrated(m).fit(X, y)
        joblib.dump(est, out)
        log(f"fit {m}: {time.time() - t0:.1f}s -> {out.name}")
    meta = {"model_file": "lgbm_temperature.joblib", "features": C.FEATURES, "classes": list(E.LABELS),
            "feature_set_used_internally": FS, "params": SEL["lgbm"]["params"], "calibration": "temperature",
            "trained_on": "1,552 training rows", "sklearn": __import__("sklearn").__version__,
            "lightgbm": __import__("lightgbm").__version__,
            "sha256": hashlib.sha256((MODELS_DIR / "lgbm_temperature.joblib").read_bytes()).hexdigest()}
    (MODELS_DIR / "model_card.json").write_text(json.dumps(meta, indent=1))


def stage_test():
    out = EXP / "06_test_predictions.csv"
    if out.exists():
        log("test: predictions already exist -> refusing to re-run (test set is used once)"); return
    assert (EXP / "06_evaluation_plan.json").exists(), "write the plan first"
    train, test = frames()
    Xt, yt = test[C.FEATURES], test[C.TARGET].astype(str).to_numpy()
    seen = set(V.setting_groups(train))
    unseen = ~V.setting_groups(test).isin(seen).to_numpy()
    parts = []
    for m in ("lgbm", "rf", "logreg"):
        est = joblib.load(MODELS_DIR / f"{m}_temperature.joblib")
        proba = pd.DataFrame(est.predict_proba(Xt), columns=list(est.classes_)).reindex(columns=E.LABELS).values
        pred = np.asarray(est.predict(Xt)).astype(str)
        parts.append(pd.DataFrame({"row_id": test.index, "model": m, "role": ROLE[m], "y_true": yt, "y_pred": pred,
                                   "unseen_setting": unseen, **{f"p_{c}": proba[:, j] for j, c in enumerate(E.LABELS)}}))
        log(f"test {m}: macro-F1 {E.fold_metrics(yt, pred, proba)['macro_f1']:.4f}")
    pd.concat(parts).to_csv(out, index=False)


def bootstrap(preds: pd.DataFrame) -> pd.DataFrame:
    """Percentile bootstrap (same resampled rows for every model -> paired)."""
    pcols = [f"p_{c}" for c in E.LABELS]
    rng = np.random.default_rng(BOOT_SEED)
    n = preds.row_id.nunique()
    by = {m: g.reset_index(drop=True) for m, g in preds.groupby("model")}
    rows = []
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        for m, g in by.items():
            s = g.iloc[idx]
            met = E.fold_metrics(s.y_true.values, s.y_pred.values, s[pcols].values)
            pc = E.per_class_table(s.y_true.values, s.y_pred.values)
            rows.append({"b": b, "model": m, **{k: met[k] for k in ("macro_f1", "accuracy", "weighted_f1", "log_loss",
                                                                      "brier", "ece_top_label")},
                         **{f"f1_{c}": pc.loc[c, "f1"] for c in E.LABELS}})
    return pd.DataFrame(rows)


def stage_bootstrap():
    out = EXP / "06_bootstrap.csv.gz"
    if out.exists():
        log("bootstrap: cached"); return
    bs = bootstrap(pd.read_csv(EXP / "06_test_predictions.csv"))
    bs.to_csv(out, index=False)
    log("bootstrap done")


def stage_shap():
    out = EXP / "06_shap_values.npz"
    if out.exists():
        log("shap: cached"); return
    import shap
    train, test = frames()
    est = joblib.load(MODELS_DIR / "lgbm_temperature.joblib")
    res = {}
    for name, frame in (("test", test), ("train", train)):
        X = frame[C.FEATURES]
        acc, logits = 0, 0
        for cc in est.calibrated_classifiers_:
            pipe = cc.estimator
            Z = pipe[:-1].transform(X)
            beta = float(cc.calibrators[0].beta_)
            sv = shap.TreeExplainer(pipe[-1]).shap_values(Z)            # (n, features, classes) raw log-odds
            sv = np.asarray(sv)
            if sv.ndim == 3 and sv.shape[1] == len(E.LABELS) and sv.shape[2] == Z.shape[1]:
                sv = sv.transpose(0, 2, 1)
            raw = pipe[-1].predict(Z, raw_score=True)
            # inner models are fitted on label-encoded y: column i <-> est.classes_[i]
            assert list(pipe[-1].classes_) == list(range(len(est.classes_)))
            order = [list(est.classes_).index(c) for c in E.LABELS]
            acc = acc + beta * sv[:, :, order]
            logits = logits + beta * raw[:, order]
        k = len(est.calibrated_classifiers_)
        res[f"{name}_shap"] = acc / k                   # mean tempered log-odds contributions
        res[f"{name}_logit"] = logits / k
        res[f"{name}_features"] = np.array(list(Z.columns))
        res[f"{name}_row_id"] = frame.index.to_numpy()
        log(f"shap {name}: {res[f'{name}_shap'].shape}")
    np.savez_compressed(out, **res)


if __name__ == "__main__":
    stages = {"plan": stage_plan, "fit": stage_fit, "test": stage_test, "bootstrap": stage_bootstrap, "shap": stage_shap}
    for s in sys.argv[1:]:
        log(f"=== {s}")
        stages[s]()
