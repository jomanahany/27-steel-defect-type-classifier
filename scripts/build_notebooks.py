"""Builds and executes the Phase 2 notebooks so their outputs are reproducible.

Usage (from the project root):  .venv\\Scripts\\python scripts\\build_notebooks.py
Interpretation cells live in scripts/notebook_text/*.md and are inserted where a
code cell is followed by a marker `#@text:<key>`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
TEXT_DIR = Path(__file__).parent / "notebook_text"

SETUP = """\
import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display
pd.set_option("display.max_columns", 40, "display.width", 160, "display.float_format", "{:,.4g}".format)
from steel_defects import config as C, data, eda, plotting as P
C.TABLES.mkdir(parents=True, exist_ok=True)"""


def text(key: str) -> str:
    p = TEXT_DIR / f"{key}.md"
    return p.read_text(encoding="utf-8") if p.exists() else f"*(interpretation `{key}` pending)*"


def build(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for kind, src in cells:
        if kind == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(src))
        elif kind == "text":
            nb.cells.append(nbf.v4.new_markdown_cell(text(src)))
        else:
            nb.cells.append(nbf.v4.new_code_cell(src))
    return nb


NB01 = [
    ("text", "01_intro"),
    ("code", SETUP),
    ("md", "## 1. Load the raw file exactly as published"),
    ("code", """raw = data.load_raw()
print("shape:", raw.shape)
print("source files:", sorted(p.name for p in C.DATA_RAW.iterdir()))
display(raw.head())"""),
    ("md", "Five random records (fixed seed):"),
    ("code", "display(raw.sample(5, random_state=C.RANDOM_STATE))"),
    ("md", "## 2. Schema: types, missing values, unique counts, ranges"),
    ("code", """schema = eda.schema_table(raw)
schema.to_csv(C.TABLES / "01_schema.csv")
print("total missing cells:", int(raw.isna().sum().sum()))
print("dtypes:", raw.dtypes.value_counts().to_dict())
display(schema)"""),
    ("md", "## 3. Validity and consistency checks\nDomain rules that must hold if the file is internally consistent. Violations are counted, not silently fixed."),
    ("code", """checks = eda.validity_checks(raw)
checks.to_csv(C.TABLES / "01_validity_checks.csv", index=False)
display(checks)"""),
    ("code", """# Drill into any violated rule so it can be judged, not just counted
for _, r in checks[checks.n_violations > 0].iterrows():
    print(f"{r.check}: {r.n_violations} rows")
box_area = (raw.X_Maximum - raw.X_Minimum + 1) * (raw.Y_Maximum - raw.Y_Minimum + 1)
fill = raw.Pixels_Areas / box_area
print("Pixels_Areas / bounding-box area: min %.3f, max %.3f" % (fill.min(), fill.max()))
print("Outside_Global_Index values:", sorted(raw.Outside_Global_Index.unique()))
print("Y extent (Y_Max - Y_Min): median %d, max %d  vs  Y_Minimum up to %d" % (
    (raw.Y_Maximum - raw.Y_Minimum).median(), (raw.Y_Maximum - raw.Y_Minimum).max(), raw.Y_Minimum.max()))"""),
    ("md", "## 4. Target: collapse the 7 one-hot fault columns into one label"),
    ("code", """df = data.add_target(raw)   # raises if any row has != 1 active fault
dist = eda.class_distribution(df[C.TARGET])
dist.to_csv(C.TABLES / "01_class_distribution.csv")
display(dist)
P.class_distribution(dist);"""),
    ("text", "01_target"),
    ("md", "## 5. Duplicates"),
    ("code", """dups = eda.duplicate_report(df)
print(dups)"""),
    ("md", "## 6. Identifiers and potential leakage\nNo column is a row ID. Columns that could act as hidden identifiers or leak production context are inspected here."),
    ("code", """cols = ["X_Minimum", "Y_Minimum", "Length_of_Conveyer", "Steel_Plate_Thickness", "TypeOfSteel_A300"]
display(df[cols].nunique().rename("n_unique").to_frame())
print("Y_Minimum range:", df.Y_Minimum.min(), "to", df.Y_Minimum.max())
# Does a single production setting (conveyor length x thickness x steel type) map to one fault?
grp = df.groupby(["Length_of_Conveyer", "Steel_Plate_Thickness", "TypeOfSteel_A300"], observed=True)[C.TARGET]
purity = grp.agg(n="size", n_classes="nunique", top_class=lambda s: s.value_counts().index[0],
                 top_share=lambda s: s.value_counts(normalize=True).iloc[0])
purity.to_csv(C.TABLES / "01_production_setting_purity.csv")
print("production-setting groups:", len(purity), "| groups with >=10 rows:", int((purity.n >= 10).sum()))
big = purity[purity.n >= 10]
print("rows in single-class groups of >=10 rows: %d of %d" % (big.loc[big.n_classes == 1, "n"].sum(), len(df)))
purity.sort_values("n", ascending=False).head(10)"""),
    ("text", "01_leakage"),
    ("md", "## 7. Fixed stratified 80/20 split\nCreated once and saved as row indices. From here on, EDA uses the **training rows only**; the test rows are not looked at again until final evaluation."),
    ("code", """split = data.make_split(df)
df["split"] = split["split"].reindex(df.index)
tab = pd.crosstab(df[C.TARGET], df["split"], margins=True)
tab["test_pct"] = (100 * tab["test"] / tab["All"]).round(1)
tab.to_csv(C.TABLES / "01_split_summary.csv")
display(tab)"""),
    ("code", """C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
df.to_csv(C.DATA_PROCESSED / "steel_faults_labeled.csv", index_label="row_id")
print("saved data/processed/steel_faults_labeled.csv", df.shape)"""),
    ("text", "01_summary"),
]

NB02 = [
    ("text", "02_intro"),
    ("code", SETUP),
    ("code", """df = data.load_dataset()
train, _test = data.train_test_frames(df)
del _test  # never inspected in EDA
X, y = train[C.FEATURES], train[C.TARGET]
print("training rows:", X.shape)
CONT = [c for c in C.FEATURES if c not in C.BINARY_FEATURES]"""),
    ("md", "## 1. Descriptive statistics, skewness and kurtosis"),
    ("code", """desc = eda.describe_with_shape(X)
desc.to_csv(C.TABLES / "02_descriptive_stats.csv")
display(desc.sort_values("skew", key=abs, ascending=False))"""),
    ("md", "## 2. Univariate distributions\nHeavy-tailed size/luminosity features are also shown on a log10 scale; the raw-scale histogram would be one spike."),
    ("code", """LOG = ["Pixels_Areas", "X_Perimeter", "Y_Perimeter", "Sum_of_Luminosity"]
P.histograms(X[CONT], "02_histograms_raw");
P.histograms(X[LOG], "02_histograms_log", ncols=4, log_cols=LOG);"""),
    ("code", """P.boxplots(X[CONT], "02_boxplots");"""),
    ("md", "### Categorical feature: steel type (count plot)"),
    ("code", """steel = np.where(train.TypeOfSteel_A300 == 1, "A300", "A400")
ct = pd.crosstab(y, steel).reindex(C.TARGETS)
ct.to_csv(C.TABLES / "02_steel_type_by_class.csv")
display(ct.assign(pct_A300=(100 * ct["A300"] / ct.sum(axis=1)).round(1)))
fig, ax = plt.subplots(figsize=(7, 3.4))
w = 0.38; xs = np.arange(len(ct))
ax.bar(xs - w/2 - 0.01, ct["A300"], w, color="#257de0", label="A300")
ax.bar(xs + w/2 + 0.01, ct["A400"], w, color="#f47230", label="A400")
ax.set_xticks(xs, [t.replace("_", " ") for t in ct.index], rotation=25, ha="right")
ax.set_ylabel("Plates"); ax.set_title("Steel type by fault class (training set)"); ax.legend()
ax.grid(axis="x", visible=False)
P.save(fig, "02_steel_type_by_class");"""),
    ("text", "02_univariate"),
    ("md", "## 3. Outlier investigation\nIQR (1.5×) and |z| > 3 flags. Nothing is removed at this stage: the question is whether outliers are errors or belong to particular fault classes."),
    ("code", """out = eda.outlier_summary(X[CONT])
out.to_csv(C.TABLES / "02_outlier_summary.csv")
display(out)
obc = eda.outliers_by_class(X[CONT], y)
obc["n_rows"] = y.value_counts().reindex(C.TARGETS)
obc.to_csv(C.TABLES / "02_outliers_by_class.csv")
display(obc)"""),
    ("code", """# Where do the most extreme size values come from?
top = train.nlargest(25, "Pixels_Areas")[C.TARGET].value_counts()
print("Fault class of the 25 largest defects (Pixels_Areas):"); print(top[top > 0])"""),
    ("text", "02_outliers"),
    ("md", "## 4. Correlation analysis\nSpearman is the primary measure (monotonic, robust to the heavy tails seen above); Pearson is saved for comparison."),
    ("code", """sp = X.corr(method="spearman"); pe = X.corr(method="pearson")
sp.to_csv(C.TABLES / "02_corr_spearman.csv"); pe.to_csv(C.TABLES / "02_corr_pearson.csv")
P.corr_heatmap(sp, "02_corr_heatmap_spearman", "Spearman correlation (training set)");
pairs = eda.high_corr_pairs(X, 0.8, "spearman")
pairs.to_csv(C.TABLES / "02_high_corr_pairs.csv", index=False)
print(len(pairs), "feature pairs with |rho| >= 0.8")
display(pairs)"""),
    ("text", "02_correlation"),
    ("md", """## 5. Variance Inflation Factor (VIF)
Computed with an intercept on the raw feature scale, for three sets:
- **(a)** all 27 features;
- **(b)** without `TypeOfSteel_A400`, which is exactly `1 − TypeOfSteel_A300` (an encoding artefact, not information);
- **(c)** *illustrative only*: additionally without the three structural near-copies `X_Maximum`, `Y_Maximum` (= minimum + small extent) and `LogOfAreas` (= log10 `Pixels_Areas`, verified in notebook 01).

Set (c) shows how much collinearity is structural; it is **not** a feature-selection decision. That decision is made in Phase 3 with cross-validation."""),
    ("code", """sets = {
    "a_all": list(X.columns),
    "b_noA400": [c for c in X.columns if c != "TypeOfSteel_A400"],
    "c_no_structural_copies": [c for c in X.columns if c not in
                               ("TypeOfSteel_A400", "X_Maximum", "Y_Maximum", "LogOfAreas")],
}
vifs = {}
for k, cols in sets.items():
    vifs[k] = eda.vif_table(X[cols])
    vifs[k].to_csv(C.TABLES / f"02_vif_{k}.csv", index=False)
    print(f"{k:24s} n={len(cols):2d}  VIF>10: {int((vifs[k].VIF > 10).sum()):2d}  "
          f"condition number (standardised): {eda.condition_number(X[cols]):,.0f}")
cmp = vifs["a_all"][["feature", "VIF"]].rename(columns={"VIF": "VIF_a"})
for k in ("b_noA400", "c_no_structural_copies"):
    cmp = cmp.merge(vifs[k][["feature", "VIF"]].rename(columns={"VIF": "VIF_" + k[0]}), on="feature", how="left")
cmp.to_csv(C.TABLES / "02_vif_comparison.csv", index=False)
display(cmp)
P.vif_bar(vifs["b_noA400"], "02_vif_without_A400", "VIF per feature (set b: TypeOfSteel_A400 removed)");
P.vif_bar(vifs["c_no_structural_copies"], "02_vif_no_structural_copies", "VIF per feature (set c: structural copies removed)");"""),
    ("text", "02_vif"),
    ("md", "## 6. Feature relationships with the fault classes"),
    ("code", """sep = eda.class_separation(X[CONT], y)
sep.to_csv(C.TABLES / "02_class_separation_kruskal.csv", index=False)
display(sep)
P.effect_size_bar(sep, "02_class_separation_effect_size");"""),
    ("code", """med = eda.class_medians(X, y)
med.to_csv(C.TABLES / "02_class_medians.csv")
display(med.T)"""),
    ("code", """top9 = sep.feature.head(9).tolist()
P.features_by_class(train, top9, "02_top_features_by_class",
                    log_cols=[c for c in top9 if c in LOG]);"""),
    ("code", """P.scatter_by_class(train, "Pixels_Areas", "Sum_of_Luminosity", "02_scatter_area_vs_luminosity", logx=True, logy=True);
P.scatter_by_class(train, "X_Minimum", "Length_of_Conveyer", "02_scatter_xmin_vs_conveyor");"""),
    ("text", "02_relationships"),
    ("md", "## 7. PCA view (optional multivariate check)\nScaler and PCA are fitted on training rows only; this is a visual check, not a preprocessing step."),
    ("code", """from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
Z = StandardScaler().fit_transform(X[CONT])
pca = PCA(random_state=C.RANDOM_STATE).fit(Z)
evr = pca.explained_variance_ratio_
print("components for 90% / 95% variance:", int(np.searchsorted(np.cumsum(evr), 0.90) + 1),
      "/", int(np.searchsorted(np.cumsum(evr), 0.95) + 1), "of", len(CONT))
P.pca_scatter(pca.transform(Z)[:, :2], y, evr, "02_pca_scatter");"""),
    ("text", "02_findings"),
]


NB03 = [
    ("text", "03_intro"),
    ("code", SETUP + """
from steel_defects import features as F, validation as V, models as M
df = data.load_dataset()
train, _test_unused = data.train_test_frames(df)
X, y = train[C.FEATURES], train[C.TARGET]
groups = V.setting_groups(train)
print("training rows:", len(X))"""),
    ("md", "## 1. Are the four candidate features exact copies?\nEach identity is checked numerically on the training rows. If a feature is an exact function of features we keep, removing it cannot remove information."),
    ("code", """dx, dy = X.X_Maximum - X.X_Minimum, X.Y_Maximum - X.Y_Minimum
ident = pd.DataFrame([
    ("TypeOfSteel_A400", "1 - TypeOfSteel_A300", (X.TypeOfSteel_A400 - (1 - X.TypeOfSteel_A300)).abs().max()),
    ("LogOfAreas", "log10(Pixels_Areas)", (X.LogOfAreas - np.log10(X.Pixels_Areas)).abs().max()),
    ("X_Maximum", "X_Minimum + 10**Log_X_Index  (checked as |log10(X_Max - X_Min) - Log_X_Index|)",
     (np.log10(dx) - X.Log_X_Index).abs().max()),
    ("Y_Maximum", "Y_Minimum + 10**Log_Y_Index  (checked as |log10(Y_Max - Y_Min) - Log_Y_Index|)",
     (np.log10(dy) - X.Log_Y_Index).abs().max()),
], columns=["feature", "exact_function_of", "max_abs_error"])
ident.to_csv(C.TABLES / "03_structural_copies.csv", index=False)
display(ident)
print("Also derived (kept): Outside_X_Index == dX / Length_of_Conveyer:",
      bool(((X.Outside_X_Index - dx / X.Length_of_Conveyer).abs() < 1e-3).all()))"""),
    ("text", "03_redundancy"),
    ("md", "## 2. Grouping proxy: production setting\nThere is no plate, batch or time ID. Candidate proxies are examined on training rows."),
    ("code", """sizes = groups.value_counts()
print(f"settings in train: {groups.nunique()} | singletons: {(sizes == 1).sum()} | largest: {sizes.max()} rows")
cov = pd.DataFrame({c: {"rows": int((y == c).sum()),
                        "n_settings": groups[y == c].nunique(),
                        "largest_setting_share": round(groups[y == c].value_counts(normalize=True).iloc[0], 2)}
                    for c in C.TARGETS}).T
cov.to_csv(C.TABLES / "03_class_setting_coverage.csv")
display(cov)"""),
    ("code", """# Is Y-position adjacency a finer plate proxy? Compare class agreement of Y-neighbours
# within a setting with what random order inside that setting would give.
t = train.assign(g=groups).sort_values(["g", "Y_Minimum"])
nxt_same = (t[C.TARGET] == t.groupby("g")[C.TARGET].shift())[t.groupby("g").cumcount() > 0]
expected = (t.groupby("g")[C.TARGET].apply(lambda s: (s.value_counts(normalize=True) ** 2).sum() * (len(s) - 1)).sum()
            / (len(t) - t.g.nunique()))
print(f"P(Y-neighbour within setting has same class): observed {nxt_same.mean():.3f}, "
      f"expected if order were random {expected:.3f}")"""),
    ("text", "03_groups"),
    ("md", "## 3. Fold feasibility: rare-class counts per validation fold"),
    ("code", """strat = list(V.primary_cv().split(X, y))
grp = list(V.grouped_splits(X, y, groups))
cnt_s, cnt_g = V.fold_class_counts(strat, y), V.fold_class_counts(grp, y)
cnt_s.to_csv(C.TABLES / "03_fold_counts_stratified.csv"); cnt_g.to_csv(C.TABLES / "03_fold_counts_grouped.csv")
summary = pd.DataFrame({"stratified_min": cnt_s.min(), "stratified_max": cnt_s.max(),
                        "grouped_min": cnt_g.min(), "grouped_max": cnt_g.max()})
display(summary)
print("grouped folds with <3 Stains:", int((cnt_g.Stains < 3).sum()), "of", len(cnt_g),
      "| with <3 Dirtiness:", int((cnt_g.Dirtiness < 3).sum()))"""),
    ("md", "## 4. Leakage probe: how much does the production setting alone 'predict'?\nA lookup table (majority class of the setting in the training fold) is scored on both schemes. It is a diagnostic of the validation design, not one of the three models."),
    ("code", """probe = pd.DataFrame({"stratified (random rows)": V.setting_lookup_probe(strat, y, groups),
                      "grouped by setting": V.setting_lookup_probe(grp, y, groups)})
probe.to_csv(C.TABLES / "03_leakage_probe.csv", index=False)
display(probe.agg(["mean", "std"]).T)
test_seen = V.setting_groups(_test_unused).isin(set(groups)).mean()
print(f"share of test rows whose setting also occurs in train: {test_seen:.1%}  (only setting IDs inspected; no test labels or features used)")
fig, ax = plt.subplots(figsize=(6, 2.6))
m, s = probe.mean(), probe.std()
ax.barh(m.index[::-1], m.values[::-1], xerr=s.values[::-1], color=["#f47230", "#257de0"], height=0.55, capsize=3)
for i, v in enumerate(m.values[::-1]):
    ax.text(v + 0.02, i, f"{v:.2f}", va="center")
ax.set_xlim(0, 1); ax.set_xlabel("Macro-F1 of setting-lookup probe (mean ± SD, 15 folds)")
ax.set_title("Production setting alone is predictive only when settings recur across folds")
ax.grid(axis="y", visible=False)
P.save(fig, "03_leakage_probe");"""),
    ("text", "03_validation"),
    ("md", "## 5. Preprocessing design checks (no classifier is fitted)"),
    ("code", """skew = pd.DataFrame({"raw": X[[c for c in F.LOG_FEATURES if c in X]].skew(),
                     "log10": np.log10(X[[c for c in F.LOG_FEATURES if c in X]]).skew()}).round(2)
skew.to_csv(C.TABLES / "03_skew_before_after_log.csv")
display(skew)"""),
    ("code", """tr_idx, va_idx = strat[0]
rows = []
for kind in ("linear", "tree"):
    for fs in F.FEATURE_SETS:
        prep = F.build_preprocessor(kind, fs).fit(X.iloc[tr_idx])
        Zt, Zv = prep.transform(X.iloc[tr_idx]), prep.transform(X.iloc[va_idx])
        scaled = [c for c in Zt.columns if c not in F.BINARY]
        rows.append({"kind": kind, "feature_set": fs, "n_features_out": Zt.shape[1],
                     "nan_or_inf": int(not (np.isfinite(Zv.values).all() and np.isfinite(Zt.values).all())),
                     # scaler fitted on train fold: train means ~0, validation means not forced to 0
                     "max|mean| train fold": float(Zt[scaled].mean().abs().max()) if kind == "linear" else np.nan,
                     "max|mean| val fold": float(Zv[scaled].mean().abs().max()) if kind == "linear" else np.nan,
                     "values unchanged": bool((Zv[[c for c in Zv if c in X]] == X.iloc[va_idx][[c for c in Zv if c in X]]).all().all()) if kind == "tree" else np.nan})
checks = pd.DataFrame(rows)
checks.to_csv(C.TABLES / "03_preprocessor_checks.csv", index=False)
display(checks)
print("reduced_eng columns:", list(F.build_preprocessor("tree", "reduced_eng").fit(X).get_feature_names_out()))"""),
    ("code", """import joblib, io
for name in M.MODELS:
    pipe = M.make_pipeline(name, "reduced_eng", "balanced")
    joblib.dump(pipe, io.BytesIO())   # picklable -> can be saved and loaded by the app
    print(name, "->", pipe.named_steps["clf"])"""),
    ("text", "03_design"),
]


NB04 = [
    ("text", "04_intro"),
    ("code", SETUP + """
import json, hashlib, platform, itertools, sklearn, lightgbm, scipy
from sklearn.dummy import DummyClassifier
from steel_defects import features as F, validation as V, models as M, evaluation as E
EXP = C.PROJECT_ROOT / "reports" / "experiments"; EXP.mkdir(parents=True, exist_ok=True)
df = data.load_dataset()
train, _ = data.train_test_frames(df); del _
X, y = train[C.FEATURES], train[C.TARGET].astype(str)
groups = V.setting_groups(train)
strat = list(V.primary_cv().split(X, y))              # the SAME 15 splits for every configuration
grp = list(V.grouped_splits(X, y, groups))           # 3 shuffles x 5 grouped folds
n_tr, n_va = len(strat[0][0]), len(strat[0][1])
print(f"training rows {len(X)} | primary splits {len(strat)} (train ~{n_tr}, val ~{n_va}) | grouped splits {len(grp)}")"""),
    ("md", "## 1. Experiment plan and reproducibility record\nThe number of fits is fixed and printed **before** anything is trained."),
    ("code", """CONFIGS = [dict(model=m, feature_set=fs, class_weight=cw)
           for m in M.MODELS for fs in F.FEATURE_SETS for cw in (None, "balanced")]
plan = pd.DataFrame([
    ("E3 reference: Dummy (stratified, most_frequent)", 2, len(strat)),
    ("E3 reference: setting-lookup probe (diagnostic)", 1, len(strat)),
    ("E4 baselines: 3 models x 3 feature sets x 2 weightings", len(CONFIGS), len(strat)),
    ("E5 grouped CV: best config per model + Dummy", 4, len(grp)),
], columns=["experiment", "configs", "splits"])
plan["fits"] = plan.configs * plan.splits
display(plan)
print("classifier fits (excluding Dummy and the lookup probe):", len(CONFIGS) * len(strat) + 3 * len(grp))
split_hash = hashlib.sha256(b"".join(np.asarray(va).tobytes() for _, va in strat)).hexdigest()[:16]
run_cfg = {"date": "2026-12-11", "python": platform.python_version(), "sklearn": sklearn.__version__,
           "lightgbm": lightgbm.__version__, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
           "random_state": C.RANDOM_STATE, "primary_cv": "RepeatedStratifiedKFold(5, 3, random_state=42)",
           "grouped_cv": "StratifiedGroupKFold(5, shuffle=True) seeds 42,43,44; groups=conveyor|thickness|steel",
           "primary_split_hash": split_hash, "n_train_rows": len(X),
           "configs": [{**c, "estimator": repr(M.make_pipeline(**c).named_steps["clf"])} for c in CONFIGS]}
(EXP / "04_run_config.json").write_text(json.dumps(run_cfg, indent=1))
print("split hash:", split_hash)"""),
    ("md", "## 2. Run (or load) the primary-CV experiments\nResults are cached in `reports/experiments/`; delete those files to re-run. Each configuration is a full `Pipeline`, refitted from scratch on every training fold."),
    ("code", """fold_path, oof_path = EXP / "04_fold_scores.csv", EXP / "04_oof_predictions.csv.gz"
if fold_path.exists() and oof_path.exists() and json.loads((EXP / "04_run_config.json").read_text())["primary_split_hash"] == split_hash:
    folds, oof = pd.read_csv(fold_path), pd.read_csv(oof_path)
    print("loaded cached results:", folds.shape)
else:
    fr, oo = [], []
    refs = {"dummy_stratified": DummyClassifier(strategy="stratified", random_state=C.RANDOM_STATE),
            "dummy_most_frequent": DummyClassifier(strategy="most_frequent")}
    for name, est in refs.items():
        f_, o_ = E.run_cv(est, X, y, strat, V.N_SPLITS, dict(model=name, feature_set="-", class_weight="-"))
        fr.append(f_); oo.append(o_)
    for cfg in CONFIGS:
        f_, o_ = E.run_cv(M.make_pipeline(**cfg), X, y, strat, V.N_SPLITS, {**cfg, "class_weight": cfg["class_weight"] or "unweighted"})
        fr.append(f_); oo.append(o_)
        print(f"{cfg['model']:6s} {cfg['feature_set']:12s} {str(cfg['class_weight']):8s} macro-F1 {f_.macro_f1.mean():.3f}")
    folds, oof = pd.concat(fr, ignore_index=True), pd.concat(oo, ignore_index=True)
    folds.to_csv(fold_path, index=False); oof.to_csv(oof_path, index=False)
probe = V.setting_lookup_probe(strat, y, groups)
print(f"setting-lookup probe (diagnostic, same splits): {probe.mean():.3f} ± {probe.std(ddof=1):.3f}")"""),
    ("md", "## 3. Summary: mean ± SD over the same 15 folds"),
    ("code", """KEY = ["model", "feature_set", "class_weight"]
metrics = ["macro_f1", "accuracy", "weighted_f1", "macro_precision", "macro_recall", "log_loss", "roc_auc_ovr_macro"]
g = folds.groupby(KEY, sort=False)
summary = g[metrics].mean().add_suffix("_mean").join(g[["macro_f1"]].std(ddof=1).add_suffix("_sd"))
summary = summary.join(g[["fit_seconds", "complexity"]].mean())
summary = summary.reset_index().sort_values("macro_f1_mean", ascending=False)
summary.to_csv(C.TABLES / "04_cv_summary.csv", index=False)
display(summary.round(3))"""),
    ("code", """MODEL_COLORS = {"logreg": "#257de0", "rf": "#00b894", "lgbm": "#f47230"}
s = summary[summary.model.isin(M.MODELS)].copy()
s["label"] = s.feature_set + " · " + s.class_weight
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharex=True)
order = [f"{fs} · {w}" for fs in F.FEATURE_SETS for w in ("unweighted", "balanced")]
for ax, m in zip(axes, M.MODELS):
    d = s[s.model == m].set_index("label").reindex(order)
    yy = np.arange(len(d))
    ax.errorbar(d.macro_f1_mean, yy, xerr=d.macro_f1_sd, fmt="o", color=MODEL_COLORS[m], ms=6, capsize=3, lw=1.2)
    for yi, v in zip(yy, d.macro_f1_mean):
        ax.text(v, yi + 0.28, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_yticks(yy, order if m == "logreg" else [""] * len(order)); ax.invert_yaxis()
    ax.set_title({"logreg": "Logistic Regression", "rf": "Random Forest", "lgbm": "LightGBM"}[m])
    ax.axvline(probe.mean(), color="#666666", ls=":", lw=1)
    ax.grid(axis="y", visible=False)
axes[1].set_xlabel("Macro-F1, mean ± SD over 15 stratified folds (dotted: setting-lookup probe)")
fig.suptitle("Baseline comparison (default hyperparameters)", fontsize=11)
fig.tight_layout(); P.save(fig, "04_baseline_macro_f1");"""),
    ("md", "## 4. Stability across the three repetitions"),
    ("code", """rep = folds[folds.model.isin(M.MODELS)].groupby(KEY + ["repeat"]).macro_f1.mean().unstack("repeat")
rep.columns = [f"repeat_{c}" for c in rep.columns]
rep["range"] = rep.max(axis=1) - rep.min(axis=1)
rep.to_csv(C.TABLES / "04_repeat_stability.csv")
display(rep.sort_values("range", ascending=False).round(4))
rank = rep.drop(columns="range").rank(ascending=False)
print("largest repeat-to-repeat range:", round(rep.range.max(), 4))
print("top config per repeat:", [rep[c].idxmax() for c in rep.columns if c.startswith("repeat")])"""),
    ("md", "## 5. Effect of feature set and class weighting (paired, corrected t-test)\nNadeau–Bengio correction for overlapping CV training sets; differences are on identical folds."),
    ("code", """def scores(m, fs, cw):
    return folds.query("model == @m and feature_set == @fs and class_weight == @cw").sort_values(["repeat", "fold"]).macro_f1.values
rows = []
for m in M.MODELS:
    for cw in ("unweighted", "balanced"):
        for a, b in [("reduced", "full"), ("reduced_eng", "reduced"), ("reduced_eng", "full")]:
            rows.append({"comparison": "feature set", "model": m, "fixed": cw, "a": a, "b": b,
                         **E.corrected_paired_ttest(scores(m, a, cw), scores(m, b, cw), n_tr, n_va)})
    for fs in F.FEATURE_SETS:
        rows.append({"comparison": "weighting", "model": m, "fixed": fs, "a": "balanced", "b": "unweighted",
                     **E.corrected_paired_ttest(scores(m, fs, "balanced"), scores(m, fs, "unweighted"), n_tr, n_va)})
tests = pd.DataFrame(rows)
tests.to_csv(C.TABLES / "04_paired_tests.csv", index=False)
display(tests.round(4))"""),
    ("md", "## 6. Per-class performance (pooled out-of-fold, mean ± SD over repeats)"),
    ("code", """pc = E.pooled_per_class(oof, KEY)
pc.to_csv(C.TABLES / "04_per_class_pooled.csv", index=False)
rare = pc[pc["class"].isin(["Stains", "Dirtiness"])].copy()
rare_wide = rare.pivot_table(index=KEY, columns="class", values=["precision_mean", "recall_mean", "f1_mean"]).round(3)
rare_wide.columns = [f"{c}_{m.replace('_mean', '')}" for m, c in rare_wide.columns]
rare_wide = rare_wide[[f"{c}_{m}" for c in ("Stains", "Dirtiness") for m in ("precision", "recall", "f1")]]
rare_wide.to_csv(C.TABLES / "04_rare_classes.csv")
print("support per repeat: Stains", int(rare.query("`class` == 'Stains'").support_mean.iloc[0]),
      "| Dirtiness", int(rare.query("`class` == 'Dirtiness'").support_mean.iloc[0]))
display(rare_wide.sort_values("Dirtiness_f1", ascending=False))"""),
    ("code", """best = (summary[summary.model.isin(M.MODELS)].sort_values("macro_f1_mean", ascending=False)
        .groupby("model", sort=False).head(1).set_index("model").loc[list(M.MODELS)])
best_keys = [tuple(r) for r in best.reset_index()[KEY].values]
print("best configuration per model (primary CV):"); display(best[["feature_set", "class_weight", "macro_f1_mean", "macro_f1_sd"]])
heat = pd.concat({f"{m} ({fs}, {cw})": pc.query("model == @m and feature_set == @fs and class_weight == @cw").set_index("class").f1_mean
                  for m, fs, cw in best_keys}, axis=1)
heat.to_csv(C.TABLES / "04_per_class_f1_best.csv")
fig, ax = plt.subplots(figsize=(7.2, 3.8))
im = ax.imshow(heat.values, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#84b9f3", "#0f4a96"]), vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(heat.shape[1]), heat.columns, rotation=12, ha="right", fontsize=8); ax.set_yticks(range(7), heat.index)
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        v = heat.values[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.6 else "#191919", fontsize=8.5)
ax.grid(False); ax.set_title("Per-class F1, best baseline per model (pooled OOF)")
fig.colorbar(im, ax=ax, fraction=0.04).outline.set_visible(False)
P.save(fig, "04_per_class_f1_best");"""),
    ("code", """from sklearn.metrics import confusion_matrix
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, (m, fs, cw) in zip(axes, best_keys):
    o = oof.query("model == @m and feature_set == @fs and class_weight == @cw")
    cm = confusion_matrix(o.y_true, o.y_pred, labels=E.LABELS, normalize="true")
    pd.DataFrame(cm, index=E.LABELS, columns=E.LABELS).to_csv(C.TABLES / f"04_confusion_{m}.csv")
    ax.imshow(cm, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#0f4a96"]), vmin=0, vmax=1)
    for i in range(7):
        for j in range(7):
            if cm[i, j] >= 0.01:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if cm[i, j] > 0.55 else "#191919")
    short = [l.replace("_", " ").replace("Other Faults", "Other") for l in E.LABELS]
    ax.set_xticks(range(7), short, rotation=35, ha="right", fontsize=8); ax.set_yticks(range(7), short, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True" if m == "logreg" else ""); ax.grid(False)
    ax.set_title(f"{m} · {fs} · {cw}", fontsize=9)
fig.suptitle("Row-normalised confusion matrices (pooled OOF, 3 repeats)", fontsize=11)
fig.tight_layout(); P.save(fig, "04_confusion_best");"""),
    ("md", "## 7. Model comparison: best configuration per model (paired, corrected)"),
    ("code", """mt = pd.DataFrame([{"a": a[0], "b": b[0], **E.corrected_paired_ttest(scores(*a), scores(*b), n_tr, n_va)}
                   for a, b in itertools.combinations(best_keys, 2)])
mt.to_csv(C.TABLES / "04_model_paired_tests.csv", index=False)
display(mt.round(4))"""),
    ("md", "## 8. Grouped CV robustness check (secondary)\nStratifiedGroupKFold by production setting, 3 shuffles. Scored on **pooled OOF predictions per shuffle**, because some grouped folds contain no Stains. Groups are a proxy (setting ≠ plate), so this estimates *unseen-setting* performance, not plate-level generalisation."),
    ("code", """gpath = EXP / "04_grouped_oof.csv.gz"
if gpath.exists():
    goof = pd.read_csv(gpath); print("loaded cached grouped results")
else:
    parts = []
    _, o_ = E.run_cv(DummyClassifier(strategy="stratified", random_state=C.RANDOM_STATE), X, y, grp, V.N_SPLITS,
                     dict(model="dummy_stratified", feature_set="-", class_weight="-")); parts.append(o_)
    for m, fs, cw in best_keys:
        _, o_ = E.run_cv(M.make_pipeline(m, fs, None if cw == "unweighted" else cw), X, y, grp, V.N_SPLITS,
                         dict(model=m, feature_set=fs, class_weight=cw)); parts.append(o_)
    goof = pd.concat(parts, ignore_index=True); goof.to_csv(gpath, index=False)
gm = E.pooled_macro_f1(goof, KEY)
sm = E.pooled_macro_f1(oof[oof.set_index(KEY).index.isin(best_keys + [("dummy_stratified", "-", "-")])], KEY)
cmp = (sm.groupby(KEY).pooled_macro_f1.agg(["mean", "std"]).add_prefix("stratified_")
       .join(gm.groupby(KEY).pooled_macro_f1.agg(["mean", "std"]).add_prefix("grouped_")))
cmp["drop"] = cmp.stratified_mean - cmp.grouped_mean
cmp.to_csv(C.TABLES / "04_grouped_vs_stratified.csv")
display(cmp.round(3))
gpc = E.pooled_per_class(goof, KEY)
gpc.to_csv(C.TABLES / "04_grouped_per_class.csv", index=False)
display(gpc.pivot_table(index="class", columns="model", values="f1_mean").reindex(E.LABELS).round(3))"""),
    ("code", """c = cmp.reset_index()
c = c[c.model.isin(M.MODELS)].set_index("model").loc[list(M.MODELS)]
fig, ax = plt.subplots(figsize=(6.6, 3.0))
yy = np.arange(len(c))
ax.barh(yy - 0.19, c.stratified_mean, 0.36, xerr=c.stratified_std, color="#257de0", label="Stratified (random rows)", capsize=2)
ax.barh(yy + 0.19, c.grouped_mean, 0.36, xerr=c.grouped_std, color="#f47230", label="Grouped by production setting", capsize=2)
for yi, (a, b) in enumerate(zip(c.stratified_mean, c.grouped_mean)):
    ax.text(a + 0.01, yi - 0.19, f"{a:.3f}", va="center", fontsize=8); ax.text(b + 0.01, yi + 0.19, f"{b:.3f}", va="center", fontsize=8)
ax.set_yticks(yy, ["Logistic Regression", "Random Forest", "LightGBM"]); ax.invert_yaxis()
ax.set_xlim(0, 1); ax.set_xlabel("Macro-F1 on pooled OOF predictions (mean ± SD over 3 repeats)")
ax.set_title("Known vs unseen production settings (best baseline per model)")
ax.legend(loc="lower right", fontsize=8); ax.grid(axis="y", visible=False)
P.save(fig, "04_grouped_vs_stratified");"""),
    ("text", "04_findings"),
]


def main(execute: bool = True) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from nb05 import cells as nb05_cells  # later notebooks live in their own modules
    from nb06 import cells as nb06_cells

    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    for name, cells in [("01_Data_Inspection", NB01), ("02_Exploratory_Data_Analysis", NB02),
                        ("03_Preprocessing_and_Validation_Design", NB03), ("04_Baseline_Models", NB04),
                        ("05_Model_Optimization", nb05_cells(SETUP)),
                        ("06_Final_Evaluation_and_Explainability", nb06_cells(SETUP))]:
        if only and not any(name.startswith(o) for o in only):
            continue
        nb = build(cells)
        if execute:
            NotebookClient(nb, timeout=600, kernel_name="python3",
                           resources={"metadata": {"path": str(NB_DIR)}}).execute()
        nbf.write(nb, NB_DIR / f"{name}.ipynb")
        print("wrote", name)


if __name__ == "__main__":
    main(execute="--no-exec" not in sys.argv)
