"""Extended analysis (Phase 7): goes beyond the course requirements. Training rows only, except where marked.

Usage:  .venv\\Scripts\\python scripts\\run_extras.py [stage ...] [--force]
Stages: benchmark curves holdout ablation permutation surrogate slices mcnemar  (each caches to reports/experiments/07_*)

Nothing here changes the deployed model, its features, its calibration or the review threshold. The test set is
only read by `permutation`, `surrogate` and `slices` (to describe the fixed deployed model) and by `mcnemar` (which
re-uses the recorded test predictions). No choice is made from those numbers.

  benchmark   ten algorithms on the same 15 folds: scores, per-class F1, Friedman + Nemenyi ranking, error overlap
  curves      learning curves (does more data help?) for the three main models
  holdout     one random 80/20 split against repeated cross-validation: how much does a single split mislead?
  ablation    feature groups removed or used alone (LightGBM), with corrected paired t-tests
  permutation permutation importance of the deployed model (single features and whole groups), compared with SHAP
  surrogate   a shallow decision tree that imitates the deployed model: readable rules and their fidelity
  slices      where the model is strong and weak: accuracy by steel type, thickness, size, position ...
  mcnemar     paired exact McNemar tests between the three final models on the recorded test predictions
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from steel_defects import config as C, data, evaluation as E, models as M, validation as V  # noqa: E402
from steel_defects.features import FEATURE_SETS, build_preprocessor  # noqa: E402

OUT = ROOT / "reports" / "experiments"
MODEL_FILE = ROOT / "models" / "lgbm_temperature.joblib"
JOBS = -1
SEED = C.RANDOM_STATE
CLASSES = list(C.TARGETS)
REDUCED = FEATURE_SETS["reduced"]
SETTING = list(V.GROUP_KEYS)
SEL = json.loads((OUT / "05_selected.json").read_text())
WEIGHT = {"lgbm": "balanced", "rf": "balanced", "logreg": None}
ALGORITHMS = {"logreg": "Logistic Regression", "rf": "Random Forest", "lgbm": "LightGBM"}

# Feature groups used by the ablation, the grouped permutation importance and the app.
GROUPS = {
    "Position": ["X_Minimum", "Y_Minimum"],
    "Size": ["Pixels_Areas", "X_Perimeter", "Y_Perimeter", "Log_X_Index", "Log_Y_Index", "SigmoidOfAreas"],
    "Luminosity": ["Sum_of_Luminosity", "Minimum_of_Luminosity", "Maximum_of_Luminosity", "Luminosity_Index"],
    "Shape": ["Edges_Index", "Empty_Index", "Square_Index", "Outside_X_Index", "Edges_X_Index", "Edges_Y_Index",
              "Outside_Global_Index", "Orientation_Index"],
    "Production setting": SETTING,
}
assert sorted(sum(GROUPS.values(), [])) == sorted(REDUCED)


class _Cols:
    """Picklable column selector for an arbitrary feature subset (the project's own preprocessors use named sets)."""

    def __init__(self, cols):
        self.cols = list(cols)

    def __call__(self, X):
        return X[self.cols]


def log(msg):
    line = f"{time.strftime('%H:%M:%S')}  [extras] {msg}"
    print(line, flush=True)
    with open(OUT / "07_run_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def frames():
    train, test = data.train_test_frames(data.load_dataset())
    return train, test


def train_xy():
    train, _ = frames()
    return train[C.FEATURES], train[C.TARGET].astype(str).to_numpy(dtype=object)


def test_xy():
    _, test = frames()
    return test[C.FEATURES], test[C.TARGET].astype(str).to_numpy(dtype=object)


def tuned_pipeline(kind: str, columns=None) -> Pipeline:
    """The selected Phase 5 configuration, uncalibrated, with n_jobs=1 for parallel folds."""
    p = dict(SEL[kind]["params"])
    cw = p.pop("class_weight", WEIGHT[kind])
    extra = {"subsample_freq": 1, "n_jobs": 1} if kind == "lgbm" else ({"n_jobs": 1} if kind == "rf" else {})
    pipe = M.make_pipeline(kind, "reduced", cw, **extra, **p)
    if columns is not None:  # ablation: keep only these columns after the project's preprocessing
        from sklearn.preprocessing import FunctionTransformer
        pipe.steps.insert(1, ("subset", FunctionTransformer(_Cols(columns))))
    return pipe


def linear_prep():
    return build_preprocessor("linear", "reduced")


def tree_prep():
    return build_preprocessor("tree", "reduced")


def primary_folds(X, y, seed):
    return list(V.primary_cv(seed).split(X, y))


def per_class(y, pred, classes=CLASSES) -> pd.DataFrame:
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    return pd.DataFrame({"fault": classes, "precision": p, "recall": r, "f1": f, "support": n})


def corrected_ttest(a, b, n_train, n_valid) -> dict:
    r = E.corrected_paired_ttest(np.asarray(a, float), np.asarray(b, float), n_train, n_valid)
    return {"diff": float(r["mean_diff"]), "t": float(r["t"]), "p": float(r["p_value"]) if np.isfinite(r["t"]) else 0.0}


def scores(y, proba) -> dict:
    m = E.fold_metrics(y, np.asarray(CLASSES)[proba.argmax(1)], proba)
    return {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "log_loss": m["log_loss"], "brier": m["brier"],
            "ece": m["ece_top_label"], "roc_auc": m["roc_auc_ovr_macro"]}


def fit_score(model, X, y, tr, va, tags, keep_proba=False, train_score=False):
    warnings.filterwarnings("ignore")
    model = clone(model)
    t = time.perf_counter()
    model.fit(X.iloc[tr], y[tr])
    sec = time.perf_counter() - t
    p = pd.DataFrame(model.predict_proba(X.iloc[va]), columns=list(model.classes_)).reindex(
        columns=CLASSES, fill_value=0.0).to_numpy()
    p = np.clip(p, 1e-15, 1)
    p = p / p.sum(1, keepdims=True)
    row = {**tags, "fit_seconds": round(sec, 2), **scores(y[va], p)}
    if train_score:
        q = pd.DataFrame(model.predict_proba(X.iloc[tr]), columns=list(model.classes_)).reindex(
            columns=CLASSES, fill_value=0.0).to_numpy()
        row["train_macro_f1"] = f1_score(y[tr], np.asarray(CLASSES)[q.argmax(1)], labels=CLASSES, average="macro",
                                         zero_division=0)
    return row, (va, p, np.asarray(CLASSES, dtype=object)) if keep_proba else None


def run(jobs):
    return Parallel(JOBS)(delayed(fit_score)(*a, **k) for a, k in jobs)


def setting_key(X):
    return V.setting_groups(X)


# ---------------------------------------------------------------------------------------------------- benchmark
def benchmark_models() -> dict:
    """Name -> (short description, pipeline). The three main models use their tuned settings, uncalibrated, so
    the comparison is like for like; the seven others use library defaults plus class weights where offered."""
    lin = linear_prep()
    tuned = {k: tuned_pipeline(k) for k in ALGORITHMS}
    return {
        "Dummy (stratified)": ("chance level", Pipeline([("prep", tree_prep()),
                                                         ("clf", DummyClassifier(strategy="stratified", random_state=SEED))])),
        "Naive Bayes": ("Gaussian, log + scaled", Pipeline([("prep", clone(lin)), ("clf", GaussianNB())])),
        "k-Nearest Neighbours": ("k = 5, distance-weighted, log + scaled", Pipeline([
            ("prep", clone(lin)), ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance"))])),
        "Decision Tree": ("single tree, balanced weights", Pipeline([
            ("prep", tree_prep()), ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=SEED))])),
        "Logistic Regression": ("tuned, linear", tuned["logreg"]),
        "SVM (RBF kernel)": ("C = 10, balanced weights, log + scaled", Pipeline([
            ("prep", clone(lin)), ("clf", SVC(C=10, class_weight="balanced", probability=True, random_state=SEED))])),
        "Neural network (MLP)": ("2 hidden layers 64-32, early stopping, log + scaled", Pipeline([
            ("prep", clone(lin)), ("clf", MLPClassifier((64, 32), alpha=1e-3, max_iter=2000, early_stopping=True,
                                                         random_state=SEED))])),
        "Extra Trees": ("500 trees, balanced weights", Pipeline([
            ("prep", tree_prep()), ("clf", ExtraTreesClassifier(500, class_weight="balanced", random_state=SEED,
                                                                      n_jobs=1))])),
        "Random Forest": ("tuned, bagging", tuned["rf"]),
        "LightGBM": ("tuned, boosting (deployed family)", tuned["lgbm"]),
        "Soft voting (LGBM + RF + SVM)": ("average of three probability outputs", VotingClassifier(
            [("lgbm", clone(tuned["lgbm"])), ("rf", clone(tuned["rf"])),
             ("svm", Pipeline([("prep", clone(lin)), ("clf", SVC(C=10, class_weight="balanced", probability=True,
                                                                  random_state=SEED))]))], voting="soft")),
    }


def nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6 * n)))


def stage_benchmark():
    X, y = train_xy()
    folds = primary_folds(X, y, SEED)
    models = benchmark_models()
    jobs = [((m, X, y, tr, va, dict(model=name, fold=f)), {"keep_proba": True})
            for name, (_, m) in models.items() for f, (tr, va) in enumerate(folds)]
    res = run(jobs)
    df = pd.DataFrame([r for r, _ in res])
    df.to_csv(OUT / "07_benchmark_folds.csv", index=False)

    # per-class F1 and out-of-fold predictions (first repeat) for the error-overlap analysis
    oof_pred = {n: np.empty(len(y), object) for n in models}
    pooled = {n: ([], []) for n in models}
    for r, (va, p, cls) in res:
        pred = cls[p.argmax(1)]
        pooled[r["model"]][0].append(y[va])
        pooled[r["model"]][1].append(pred)
        if r["fold"] < 5:
            oof_pred[r["model"]][va] = pred
    pc = pd.concat([per_class(np.concatenate(a), np.concatenate(b)).assign(model=n) for n, (a, b) in pooled.items()])
    pc["support"] //= 3
    pc.to_csv(OUT / "07_benchmark_per_class.csv", index=False)
    pd.DataFrame({"true": y, **oof_pred}).to_csv(OUT / "07_benchmark_oof_repeat1.csv", index=False)

    # summary, ranks and tests
    g = df.groupby("model", sort=False)
    s = g[["macro_f1", "accuracy", "log_loss", "brier", "ece", "roc_auc", "fit_seconds"]].mean()
    s["macro_f1_sd"] = g.macro_f1.std()
    s["description"] = [models[n][0] for n in s.index]
    wide = df.pivot(index="fold", columns="model", values="macro_f1")[list(models)]
    ranks = wide.rank(axis=1, ascending=False)
    s["mean_rank"] = ranks.mean()
    n_tr, n_va = len(folds[0][0]), len(folds[0][1])
    t = {n: corrected_ttest(wide[n], wide["LightGBM"], n_tr, n_va) for n in models if n != "LightGBM"}
    s["diff_vs_lgbm"] = [t[n]["diff"] if n in t else 0.0 for n in s.index]
    s["p_vs_lgbm"] = [t[n]["p"] if n in t else np.nan for n in s.index]
    s.sort_values("macro_f1", ascending=False).reset_index().to_csv(OUT / "07_benchmark_summary.csv", index=False)
    fr = stats.friedmanchisquare(*[wide[c] for c in wide])
    facts = {"friedman_chi2": float(fr.statistic), "friedman_p": float(fr.pvalue), "k": len(models),
             "n_folds": len(wide), "nemenyi_cd": nemenyi_cd(len(models), len(wide)),
             "mean_ranks": ranks.mean().sort_values().round(3).to_dict()}
    # error overlap between the strongest models (repeat 1 out-of-fold)
    top = ["LightGBM", "Random Forest", "Extra Trees", "SVM (RBF kernel)", "Neural network (MLP)", "Logistic Regression"]
    wrong = pd.DataFrame({n: oof_pred[n] != y for n in top})
    ov = pd.DataFrame([(a, b, float((wrong[a] & wrong[b]).sum() / max(1, (wrong[a] | wrong[b]).sum())),
                        float(((oof_pred[a] != oof_pred[b])).mean())) for a in top for b in top],
                      columns=["a", "b", "shared_error_share", "disagreement"])
    ov.to_csv(OUT / "07_error_overlap.csv", index=False)
    facts["oracle_accuracy_top3"] = float((~wrong[["LightGBM", "Random Forest", "SVM (RBF kernel)"]]).any(axis=1).mean())
    facts["all_top_wrong_share"] = float(wrong.all(axis=1).mean())
    (OUT / "07_benchmark_facts.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- curves
def stage_curves():
    X, y = train_xy()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    jobs = []
    for frac in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
        for f, (tr, va) in enumerate(folds):
            sub = tr if frac == 1 else train_test_split(tr, train_size=frac, stratify=y[tr], random_state=SEED + f)[0]
            for kind in ALGORITHMS:
                jobs.append(((tuned_pipeline(kind), X, y, sub, va,
                              dict(model=kind, fraction=frac, n_train=len(sub), fold=f)), {"train_score": True}))
    df = pd.DataFrame([r for r, _ in run(jobs)])
    df.groupby(["model", "fraction"]).agg(
        n_train=("n_train", "mean"), macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        train_macro_f1=("train_macro_f1", "mean"), log_loss=("log_loss", "mean")).reset_index().to_csv(
        OUT / "07_learning_curves.csv", index=False)


# ---------------------------------------------------------------------------------------------------- holdout
def stage_holdout():
    """30 different single 80/20 splits of the training rows, against the 5 x 3 cross-validation estimate."""
    X, y = train_xy()
    jobs = []
    for s in range(30):
        tr, va = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=1000 + s)
        for kind in ALGORITHMS:
            jobs.append(((tuned_pipeline(kind), X, y, tr, va, dict(model=kind, split=s, scheme="single split")), {}))
    for f, (tr, va) in enumerate(primary_folds(X, y, SEED)):
        for kind in ALGORITHMS:
            jobs.append(((tuned_pipeline(kind), X, y, tr, va, dict(model=kind, split=f, scheme="cv fold")), {}))
    df = pd.DataFrame([r for r, _ in run(jobs)])
    df.to_csv(OUT / "07_holdout_vs_cv.csv", index=False)


# ---------------------------------------------------------------------------------------------------- ablation
def stage_ablation():
    X, y = train_xy()
    folds = primary_folds(X, y, SEED)
    configs = {"All 23 features": REDUCED}
    for g, cols in GROUPS.items():
        configs[f"without {g}"] = [c for c in REDUCED if c not in cols]
    for g, cols in GROUPS.items():
        configs[f"only {g}"] = cols
    jobs = [((tuned_pipeline("lgbm", cols), X, y, tr, va,
              dict(config=name, fold=f)), {"keep_proba": True})
            for name, cols in configs.items() for f, (tr, va) in enumerate(folds)]
    res = run(jobs)
    df = pd.DataFrame([r for r, _ in res])
    wide = df.pivot(index="fold", columns="config", values="macro_f1")
    n_tr, n_va = len(folds[0][0]), len(folds[0][1])
    rows = []
    for name, cols in configs.items():
        t = corrected_ttest(wide[name], wide["All 23 features"], n_tr, n_va)
        rows.append(dict(config=name, n_features=len(cols), macro_f1=wide[name].mean(), macro_f1_sd=wide[name].std(),
                         log_loss=df[df.config == name].log_loss.mean(), diff=t["diff"], p=t["p"]))
    pd.DataFrame(rows).to_csv(OUT / "07_ablation.csv", index=False)
    pooled = {}
    for r, (va, p, cls) in res:
        a = pooled.setdefault(r["config"], ([], []))
        a[0].append(y[va]), a[1].append(cls[p.argmax(1)])
    pd.concat([per_class(np.concatenate(a), np.concatenate(b)).assign(config=n) for n, (a, b) in pooled.items()]
              ).to_csv(OUT / "07_ablation_per_class.csv", index=False)


# ---------------------------------------------------------------------------------------------------- permutation
def stage_permutation():
    """Permutation importance of the deployed model on the 389 test plates (describes the fixed model)."""
    model = joblib.load(MODEL_FILE)
    X, y = test_xy()
    X = X.reset_index(drop=True)
    cls = np.asarray(model.classes_)

    def score(Xp):
        return f1_score(y, cls[model.predict_proba(Xp).argmax(1)], average="macro")

    base, rng, rows = score(X), np.random.default_rng(SEED), []
    units = [(f, "feature", [f]) for f in REDUCED] + [(g, "group", c) for g, c in GROUPS.items()]
    for name, kind, cols in units:
        drops = []
        for _ in range(20):
            Xp = X.copy()
            idx = rng.permutation(len(X))
            Xp[cols] = X[cols].to_numpy()[idx]  # whole group moved together, so its internal relations stay intact
            if "TypeOfSteel_A300" in cols:
                Xp["TypeOfSteel_A400"] = 1 - Xp["TypeOfSteel_A300"]
            drops.append(base - score(Xp))
        rows.append(dict(name=name, kind=kind, mean_drop=float(np.mean(drops)), sd_drop=float(np.std(drops, ddof=1))))
    df = pd.DataFrame(rows)
    with np.load(OUT / "06_shap_values.npz", allow_pickle=True) as z:
        shap_imp = pd.Series(np.abs(z["test_shap"]).mean(axis=(0, 2)), [str(f) for f in z["test_features"]])
    df["mean_abs_shap"] = df.name.map(shap_imp)
    df.loc[df.kind == "group", "mean_abs_shap"] = [shap_imp[c].sum() for c in GROUPS.values()]
    df.to_csv(OUT / "07_permutation.csv", index=False)
    f = df[df.kind == "feature"]
    facts = {"base_macro_f1": base, "spearman_permutation_vs_shap": float(f.mean_drop.corr(f.mean_abs_shap, method="spearman"))}
    (OUT / "07_permutation_facts.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- surrogate
def stage_surrogate():
    """Global surrogate: a shallow tree trained to copy the deployed model's answers on the training rows."""
    model = joblib.load(MODEL_FILE)
    (Xtr, ytr), (Xte, yte) = train_xy(), test_xy()
    mtr, mte = model.predict(Xtr), model.predict(Xte)
    rows, trees = [], {}
    for depth in range(1, 11):
        t = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=10, random_state=SEED).fit(Xtr[REDUCED], mtr)
        st, se = t.predict(Xtr[REDUCED]), t.predict(Xte[REDUCED])
        rows.append(dict(depth=depth, leaves=t.get_n_leaves(), fidelity_train=(st == mtr).mean(),
                         fidelity_test=(se == mte).mean(), accuracy_test=(se == yte).mean(),
                         macro_f1_test=f1_score(yte, se, average="macro")))
        trees[depth] = t
    pd.DataFrame(rows).to_csv(OUT / "07_surrogate.csv", index=False)
    joblib.dump(trees[6], OUT / "07_surrogate_depth6.joblib")
    (OUT / "07_surrogate_rules.txt").write_text(export_text(trees[6], feature_names=REDUCED, decimals=3),
                                                encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- slices
def segments(X: pd.DataFrame, conf: np.ndarray, train_X: pd.DataFrame) -> dict:
    """Segment name -> labels per row. Cut points come from the training rows."""
    area_q = np.quantile(train_X.Pixels_Areas, [.25, .5, .75])
    lum = X.Sum_of_Luminosity / X.Pixels_Areas
    lum_q = np.quantile(train_X.Sum_of_Luminosity / train_X.Pixels_Areas, [1 / 3, 2 / 3])
    conv_q = np.quantile(train_X.Length_of_Conveyer, [1 / 3, 2 / 3])
    counts = setting_key(train_X).value_counts()
    seen = setting_key(X).map(counts).fillna(0).to_numpy()
    cut = lambda v, q, labels: pd.cut(v, [-np.inf, *q, np.inf], labels=labels).astype(str)  # noqa: E731
    return {
        "Steel type": np.where(X.TypeOfSteel_A300 == 1, "A300", "A400"),
        "Plate thickness": pd.cut(X.Steel_Plate_Thickness, [0, 40, 60, 80, 100, 150, 300],
                                  labels=["≤40", "41-60", "61-80", "81-100", "101-150", ">150"]).astype(str).to_numpy(),
        "Defect size (area)": cut(X.Pixels_Areas, area_q, ["smallest 25%", "small", "large", "largest 25%"]).to_numpy(),
        "Mean brightness": cut(lum, lum_q, ["dark", "medium", "bright"]).to_numpy(),
        "Conveyor length": cut(X.Length_of_Conveyer, conv_q, ["short", "medium", "long"]).to_numpy(),
        "Position across strip": pd.cut(X.X_Minimum, [-1, 200, 600, 1000, 1e6],
                                        labels=["0-200", "200-600", "600-1000", ">1000"]).astype(str).to_numpy(),
        "Setting frequency": pd.cut(seen, [-1, 0, 5, 20, 1e9], labels=["unseen (0)", "rare (1-5)", "common (6-20)",
                                                                       "frequent (>20)"]).astype(str).to_numpy(),
        "Model confidence": pd.cut(conf, [0, .4, .6, .8, .9, 1.01], labels=["<40%", "40-60%", "60-80%", "80-90%",
                                                                           "≥90%"]).astype(str).to_numpy(),
    }


def slice_table(y, proba, cls, segs, source) -> pd.DataFrame:
    pred, conf = cls[proba.argmax(1)], proba.max(1)
    overall = (pred == y).mean()
    rows = []
    for seg, lab in segs.items():
        for v in pd.unique(lab):
            k = lab == v
            if k.sum() == 0:
                continue
            present = [c for c in CLASSES if (y[k] == c).any()]
            acc = (pred[k] == y[k]).mean()
            # Wilson interval for accuracy
            n, z = k.sum(), 1.96
            centre = (acc + z * z / (2 * n)) / (1 + z * z / n)
            half = z * np.sqrt(acc * (1 - acc) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            rows.append(dict(source=source, segment=seg, value=v, n=int(n), accuracy=acc, acc_low=centre - half,
                             acc_high=centre + half, macro_f1=f1_score(y[k], pred[k], labels=present, average="macro"),
                             mean_confidence=conf[k].mean(), gap_vs_overall=acc - overall,
                             main_fault=pd.Series(y[k]).value_counts().index[0],
                             main_fault_share=pd.Series(y[k]).value_counts(normalize=True).iloc[0]))
    return pd.DataFrame(rows)


def stage_slices():
    (Xtr, ytr), (Xte, yte) = train_xy(), test_xy()
    o = pd.read_csv(OUT / "05_calibration_oof.csv.gz").query("model == 'lgbm' and calibration == 'temperature'")
    cls = np.asarray(CLASSES, dtype=object)
    p = np.stack([o[o.repeat == r].set_index("row_id").loc[Xtr.index, [f"p_{c}" for c in CLASSES]].to_numpy()
                  for r in range(3)])
    y = ytr
    # cross-validation: the three repeats stacked (each training plate appears three times)
    Y, P, XX = np.tile(y, 3), p.reshape(-1, len(cls)), pd.concat([Xtr] * 3, ignore_index=True)
    # segment cut points use all training rows; "setting frequency" for out-of-fold rows uses the whole training set,
    # so it describes how common the setting is, not whether it was in that fold's training part
    cv = slice_table(Y, P, cls, segments(XX, P.max(1), Xtr), "cross-validation (training plates, 3 repeats)")
    cv["n"] //= 3
    model = joblib.load(MODEL_FILE)
    q = model.predict_proba(Xte)
    test = slice_table(yte, q, np.asarray(model.classes_, dtype=object), segments(Xte, q.max(1), Xtr), "test (389 plates)")
    pd.concat([cv, test]).to_csv(OUT / "07_slices.csv", index=False)
    # per-class recall within steel type and thickness (cross-validation)
    pred = cls[P.argmax(1)]
    segs = segments(XX, P.max(1), Xtr)
    rows = []
    for seg in ("Steel type", "Plate thickness", "Defect size (area)"):
        for v in pd.unique(segs[seg]):
            for c in CLASSES:
                k = (segs[seg] == v) & (Y == c)
                if k.sum() >= 3 * 5:
                    rows.append(dict(segment=seg, value=v, fault=c, n=int(k.sum() // 3), recall=(pred[k] == c).mean()))
    pd.DataFrame(rows).to_csv(OUT / "07_slices_class_recall.csv", index=False)
    # the most frequent confusions, with how confident the model was when it made them
    wrong = pred != Y
    conf = pd.DataFrame({"true": Y[wrong], "pred": pred[wrong], "conf": P.max(1)[wrong]})
    conf.groupby(["true", "pred"]).conf.agg(["size", "mean"]).rename(columns={"size": "n", "mean": "mean_confidence"}
                                                                   ).div([3, 1]).sort_values("n", ascending=False
                                                                   ).reset_index().to_csv(OUT / "07_confusions.csv", index=False)


# ---------------------------------------------------------------------------------------------------- mcnemar
def stage_mcnemar():
    long = pd.read_csv(OUT / "06_test_predictions.csv")
    p = long.pivot(index="row_id", columns="model", values="y_pred").add_suffix("_pred")
    p["true"] = long.drop_duplicates("row_id").set_index("row_id").y_true
    rows = []
    for a, b in (("lgbm", "rf"), ("lgbm", "logreg"), ("rf", "logreg")):
        ra, rb = p[f"{a}_pred"] == p.true, p[f"{b}_pred"] == p.true
        n01, n10 = int((ra & ~rb).sum()), int((~ra & rb).sum())
        rows.append(dict(a=a, b=b, a_right_b_wrong=n01, a_wrong_b_right=n10, both_right=int((ra & rb).sum()),
                         both_wrong=int((~ra & ~rb).sum()),
                         p_exact=float(stats.binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0))
    pd.DataFrame(rows).to_csv(OUT / "07_mcnemar.csv", index=False)


STAGES = {
    "benchmark": (stage_benchmark, OUT / "07_benchmark_facts.json"),
    "curves": (stage_curves, OUT / "07_learning_curves.csv"),
    "holdout": (stage_holdout, OUT / "07_holdout_vs_cv.csv"),
    "ablation": (stage_ablation, OUT / "07_ablation_per_class.csv"),
    "permutation": (stage_permutation, OUT / "07_permutation_facts.json"),
    "surrogate": (stage_surrogate, OUT / "07_surrogate_rules.txt"),
    "slices": (stage_slices, OUT / "07_confusions.csv"),
    "mcnemar": (stage_mcnemar, OUT / "07_mcnemar.csv"),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="*", help=f"any of: {', '.join(STAGES)}")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if bad := set(args.stages) - set(STAGES):
        ap.error(f"unknown stage: {', '.join(sorted(bad))}")
    warnings.filterwarnings("ignore")
    for name in args.stages or STAGES:
        fn, done = STAGES[name]
        if done.exists() and not args.force:
            log(f"{name}: already done, skipped")
            continue
        t0 = time.time()
        log(f"{name}: started")
        fn()
        log(f"{name}: finished in {time.time() - t0:.0f} s")
