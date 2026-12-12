"""Phase 5 compute: tuning, re-scoring, complexity curves, calibration, grouped CV.

Usage:  .venv\\Scripts\\python scripts\\run_phase5.py <stage> [<stage> ...]
Stages: tune  rescore  curves  calibrate  grouped     (each caches to reports/experiments/05_*)
Only training rows are used. The test set is never loaded beyond the split that excludes it.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)

from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, validation_curve  # noqa: E402

from steel_defects import config as C, data, evaluation as E, models as M, tuning as T, validation as V  # noqa: E402

EXP = ROOT / "reports" / "experiments"
EXP.mkdir(parents=True, exist_ok=True)
RESCORE_SEED = 2026
FS = "reduced"
WEIGHT = {"lgbm": "balanced", "rf": "balanced", "logreg": None}   # D25
N_JOBS = -1

df = data.load_dataset()
train, _ = data.train_test_frames(df)
del _
X, y = train[C.FEATURES], train[C.TARGET].astype(str)
groups = V.setting_groups(train)
n_tr = int(len(X) * 0.8)
n_va = len(X) - n_tr


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def pipe(model, params=None, n_jobs=1):
    p = dict(params or {})
    if model != "logreg":
        p.setdefault("n_jobs", n_jobs)   # 1 inside parallel CV / search workers
    cw = p.pop("class_weight", WEIGHT[model])   # RF search also tries balanced_subsample
    return M.make_pipeline(model, FS, cw, **{**T.FIXED[model], **p})


# ------------------------------------------------------------------ tune
def stage_tune():
    for model in ("logreg", "rf", "lgbm"):
        out = EXP / f"05_search_{model}.csv"
        if out.exists():
            log(f"tune {model}: cached"); continue
        base = pipe(model)
        cv = V.tuning_cv(C.RANDOM_STATE)
        kw = dict(scoring="f1_macro", cv=cv, n_jobs=N_JOBS, return_train_score=True, refit=False)
        if T.N_ITER[model] is None:
            search = GridSearchCV(base, T.SPACES[model], **kw)
        else:
            search = RandomizedSearchCV(base, T.SPACES[model], n_iter=T.N_ITER[model],
                                        random_state=C.RANDOM_STATE, **kw)
        t0 = time.time()
        search.fit(X, y)
        res = T.one_se_choice(search.cv_results_, model, cv.get_n_splits())
        res["params"] = res["params"].apply(lambda p: json.dumps(T.strip(p), default=str))
        res.to_csv(out, index=False)
        log(f"tune {model}: {len(res)} candidates x 5 folds in {time.time() - t0:.0f}s; "
            f"best {res.mean_test_score.max():.4f}")


def chosen():
    """best and one-SE-simplest params per model from the cached searches."""
    sel = {}
    for model in ("logreg", "rf", "lgbm"):
        r = pd.read_csv(EXP / f"05_search_{model}.csv")
        sel[model] = {"best": json.loads(r.loc[r.is_best, "params"].iloc[0]),
                      "one_se": json.loads(r.loc[r.is_1se_simplest, "params"].iloc[0])}
    return sel


# ------------------------------------------------------------------ rescore
def stage_rescore():
    out_f, out_o = EXP / "05_rescore_folds.csv", EXP / "05_rescore_oof.csv.gz"
    if out_f.exists():
        log("rescore: cached"); return
    splits = list(V.primary_cv(RESCORE_SEED).split(X, y))
    sel = chosen()
    fr, oo = [], []
    for model in ("logreg", "rf", "lgbm"):
        variants = {"baseline": {}, "tuned_best": sel[model]["best"], "tuned_1se": sel[model]["one_se"]}
        if sel[model]["best"] == sel[model]["one_se"]:
            variants.pop("tuned_1se")
        for name, params in variants.items():
            f, o = E.run_cv(pipe(model, params), X, y, splits, V.N_SPLITS,
                            dict(model=model, variant=name), n_jobs=N_JOBS)
            fr.append(f); oo.append(o)
            log(f"rescore {model} {name}: macro-F1 {f.macro_f1.mean():.4f} ± {f.macro_f1.std():.4f}")
    pd.concat(fr).to_csv(out_f, index=False)
    pd.concat(oo).to_csv(out_o, index=False)


def selected():
    """Pre-registered rule: take the one-SE-simplest config unless, on the fresh seed-2026 splits,
    it is significantly worse than the best-scoring config (corrected paired t-test, p < 0.05)."""
    path = EXP / "05_selected.json"
    if path.exists():
        return json.loads(path.read_text())
    f = pd.read_csv(EXP / "05_rescore_folds.csv")
    sel, cho = {}, chosen()
    for model in ("logreg", "rf", "lgbm"):
        g = f[f.model == model]
        if "tuned_1se" in set(g.variant):
            a = g[g.variant == "tuned_1se"].sort_values(["repeat", "fold"]).macro_f1.values
            b = g[g.variant == "tuned_best"].sort_values(["repeat", "fold"]).macro_f1.values
            t = E.corrected_paired_ttest(a, b, n_tr, n_va)
            pick = "tuned_1se" if not (t["mean_diff"] < 0 and t["p_value"] < 0.05) else "tuned_best"
            reason = f"1se - best = {t['mean_diff']:+.4f}, p = {t['p_value']:.3f}"
        else:
            pick, reason = "tuned_best", "best is already the simplest within 1 SE"
        sel[model] = {"variant": pick, "params": cho[model]["one_se" if pick == "tuned_1se" else "best"],
                      "reason": reason}
    path.write_text(json.dumps(sel, indent=1))
    return sel


# ------------------------------------------------------------------ curves
CURVES = {
    "lgbm": [("num_leaves", [2, 4, 8, 16, 31, 63]), ("n_estimators", [50, 100, 200, 400, 800, 1600]),
             ("min_child_samples", [2, 5, 10, 20, 40, 80])],
    "rf": [("min_samples_leaf", [1, 2, 3, 5, 8, 13, 21]), ("max_features", [0.1, 0.2, 0.33, 0.5, 0.75, 1.0]),
           ("max_depth", [3, 5, 8, 12, 20, None])],
    "logreg": [("alpha", list(np.logspace(-3, 2, 11)))],
}


def stage_curves():
    out = EXP / "05_complexity_curves.csv"
    if out.exists():
        log("curves: cached"); return
    sel = selected()
    rows = []
    cv = V.tuning_cv(C.RANDOM_STATE)
    for model, specs in CURVES.items():
        params = dict(sel[model]["params"])
        for name, values in specs:
            p = {k: v for k, v in params.items() if k != name}
            if model == "lgbm" and name == "num_leaves":
                p["max_depth"] = -1   # otherwise a depth cap would hide the num_leaves effect
            tr, va = validation_curve(pipe(model, p), X, y, param_name="clf__" + name, param_range=values,
                                      cv=cv, scoring="f1_macro", n_jobs=N_JOBS)
            for v, a, b in zip(values, tr, va):
                rows.append({"model": model, "param": name, "value": str(v), "train_mean": a.mean(),
                             "val_mean": b.mean(), "val_sd": b.std(ddof=1), "selected": str(v) == str(params.get(name))})
            log(f"curve {model} {name}: done")
    pd.DataFrame(rows).to_csv(out, index=False)


# ------------------------------------------------------------------ calibrate
METHODS = ("none", "sigmoid", "isotonic", "temperature")


def stage_calibrate():
    out_f, out_o = EXP / "05_calibration_folds.csv", EXP / "05_calibration_oof.csv.gz"
    if out_f.exists():
        log("calibrate: cached"); return
    splits = list(V.primary_cv(RESCORE_SEED).split(X, y))   # same outer splits as rescore
    sel = selected()
    fr, oo = [], []
    for model in ("logreg", "rf", "lgbm"):
        base = pipe(model, sel[model]["params"])
        for method in METHODS:
            est = base if method == "none" else CalibratedClassifierCV(
                base, method=method, cv=V.tuning_cv(C.RANDOM_STATE), ensemble=True)
            # inner 5-fold calibration runs only on each outer training fold -> no leakage
            f, o = E.run_cv(est, X, y, splits, V.N_SPLITS, dict(model=model, calibration=method), n_jobs=N_JOBS)
            fr.append(f); oo.append(o)
            log(f"calibrate {model} {method}: macro-F1 {f.macro_f1.mean():.4f} log loss {f.log_loss.mean():.4f} "
                f"ECE {f.ece_top_label.mean():.4f}")
    pd.concat(fr).to_csv(out_f, index=False)
    pd.concat(oo).to_csv(out_o, index=False)


# ------------------------------------------------------------------ grouped
def stage_grouped():
    out = EXP / "05_grouped_oof.csv.gz"
    if out.exists():
        log("grouped: cached"); return
    splits = list(V.grouped_splits(X, y, groups))   # same grouped splits as Phase 4
    sel = selected()
    parts = []
    for model in ("logreg", "rf", "lgbm"):
        for name, params in (("baseline", {}), ("tuned", sel[model]["params"])):
            _, o = E.run_cv(pipe(model, params), X, y, splits, V.N_SPLITS, dict(model=model, variant=name),
                            n_jobs=N_JOBS)
            parts.append(o)
            log(f"grouped {model} {name}: done")
    pd.concat(parts).to_csv(out, index=False)


def stage_config():
    import hashlib, platform, sklearn, lightgbm, scipy
    # same fingerprint as Phase 4 (validation indices of the seed-42 primary CV) -> confirms identical training rows
    split_hash = hashlib.sha256(b"".join(np.asarray(va).tobytes() for _, va in V.primary_cv(C.RANDOM_STATE).split(X, y))).hexdigest()[:16]
    assert split_hash == json.loads((EXP / "04_run_config.json").read_text())["primary_split_hash"], "training rows changed"
    n_curve = sum(len(v) for specs in CURVES.values() for _, v in specs)
    fits = {"tune": {m: (len(list(__import__("itertools").product(*T.SPACES[m].values()))) if T.N_ITER[m] is None
                         else T.N_ITER[m]) * 5 for m in T.SPACES},
            "rescore": "<= 3 models x 3 variants x 15 folds",
            "curves": n_curve * 5,
            "calibration": "3 models x (15 uncalibrated + 3 methods x 15 outer x 5 inner)",
            "grouped": "3 models x 2 variants x 15 folds"}
    cfg = {"date": time.strftime("%Y-%m-%d"), "python": platform.python_version(), "sklearn": sklearn.__version__,
           "lightgbm": lightgbm.__version__, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
           "split_hash": split_hash, "n_train_rows": len(X), "feature_set": FS, "class_weight": WEIGHT,
           "tuning_cv": "StratifiedKFold(5, shuffle=True, random_state=42)", "search_seed": C.RANDOM_STATE,
           "rescore_cv": f"RepeatedStratifiedKFold(5, 3, random_state={RESCORE_SEED})",
           "grouped_cv": "StratifiedGroupKFold(5) seeds 42,43,44 (Phase 4 splits)",
           "calibration_inner_cv": "StratifiedKFold(5, shuffle=True, random_state=42), ensemble=True",
           "search_spaces": {m: {k: [str(v) for v in vals] for k, vals in s.items()} for m, s in T.SPACES.items()},
           "n_iter": T.N_ITER, "fixed": T.FIXED, "curves": {m: {p: [str(v) for v in vals] for p, vals in s} for m, s in CURVES.items()},
           "selection_rule": "one-SE simplest (by tuning.capacity) unless significantly worse than best on seed-2026 re-score",
           "calibration_rule": "lowest mean log loss among methods whose macro-F1 is not significantly lower than uncalibrated",
           "fits": fits}
    (EXP / "05_run_config.json").write_text(json.dumps(cfg, indent=1))
    log(f"config written ({split_hash})")


if __name__ == "__main__":
    stages = {"config": stage_config, "tune": stage_tune, "rescore": stage_rescore, "curves": stage_curves,
              "calibrate": stage_calibrate, "grouped": stage_grouped}
    for s in sys.argv[1:]:
        log(f"=== {s}")
        stages[s]()
