"""Cells of notebooks/05_Model_Optimization.ipynb. Heavy compute is done by scripts/run_phase5.py
(cached in reports/experiments/05_*); this notebook only analyses those results."""


def cells(SETUP: str) -> list[tuple[str, str]]:
    return [
        ("text", "05_intro"),
        ("code", SETUP + """
import json
from steel_defects import features as F, validation as V, models as M, evaluation as E, tuning as T
EXP = C.PROJECT_ROOT / "reports" / "experiments"
df = data.load_dataset()
train, _ = data.train_test_frames(df); del _
X, y = train[C.FEATURES], train[C.TARGET].astype(str)
n_tr, n_va = int(len(X) * 0.8), len(X) - int(len(X) * 0.8)
NAMES = {"logreg": "Logistic Regression", "rf": "Random Forest", "lgbm": "LightGBM"}
MODEL_COLORS = {"logreg": "#257de0", "rf": "#00b894", "lgbm": "#f47230"}
MODELS = ("logreg", "rf", "lgbm")
sel = json.loads((EXP / "05_selected.json").read_text())
print((EXP / "05_run_config.json").read_text())"""),
        ("md", "## 1. Hyperparameter search (StratifiedKFold 5, seed 42, training rows only)\n"
               "Small, regularisation-centred spaces (`src/steel_defects/tuning.py`). **One-SE rule:** among candidates "
               "within one standard error of the best mean score, the lowest-capacity one is preferred; it is kept unless "
               "fresh-split re-scoring (§3) shows it is significantly worse."),
        ("code", """tops = []
for m in MODELS:
    r = pd.read_csv(EXP / f"05_search_{m}.csv")
    print(f"{NAMES[m]}: {len(r)} candidates | best {r.mean_test_score.max():.4f} | {int(r.within_1se.sum())} within 1 SE | "
          f"train-val gap of best {r[r.is_best].train_minus_val.iloc[0]:.3f}, of 1-SE choice {r[r.is_1se_simplest].train_minus_val.iloc[0]:.3f}")
    t = r[r.is_best | r.is_1se_simplest | (r.index < 6)][["mean_test_score", "std_test_score", "mean_train_score",
                                                        "train_minus_val", "capacity", "is_best", "is_1se_simplest", "params"]]
    tops.append(t.assign(model=m)); display(t)
pd.concat(tops).to_csv(C.TABLES / "05_search_top.csv", index=False)
display(pd.DataFrame({m: {"chosen": s["variant"], "rule check": s["reason"], "params": json.dumps(s["params"])}
                      for m, s in sel.items()}).T)"""),
        ("md", "## 2. Complexity curves around the selected configuration\n"
               "One hyperparameter varied at a time (others at the selected values), 5-fold CV. The train–validation gap "
               "shows over-fitting; the plateau of the validation curve shows where extra capacity stops helping."),
        ("code", """cur = pd.read_csv(EXP / "05_complexity_curves.csv")
panels = list(cur.groupby(["model", "param"], sort=False).groups)
fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 3.0), sharey=True)
for ax, (m, p) in zip(axes, panels):
    d = cur[(cur.model == m) & (cur.param == p)].reset_index(drop=True)
    xs = np.arange(len(d))
    ax.plot(xs, d.train_mean, color="#c2c2c2", lw=2, marker="o", ms=3.5, label="train")
    ax.errorbar(xs, d.val_mean, yerr=d.val_sd, color=MODEL_COLORS[m], lw=2, marker="o", ms=3.5, capsize=2, label="validation")
    if d.selected.any():
        i = int(d.index[d.selected][0]); ax.plot(i, d.val_mean[i], "s", ms=10, mfc="none", mec="#191919")
    labels = ["None" if v in ("None", "nan") else v if v == "sqrt" else f"{float(v):.3g}" for v in d.value.astype(str)]
    ax.set_xticks(xs, labels, rotation=45, fontsize=7)
    ax.set_title(f"{NAMES[m]}\\n{p}", fontsize=8.5); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Macro-F1"); axes[0].legend(fontsize=7, loc="lower right")
fig.suptitle("Complexity curves (square = selected value)", fontsize=11); fig.tight_layout()
P.save(fig, "05_complexity_curves");
cur.to_csv(C.TABLES / "05_complexity_curves.csv", index=False)"""),
        ("text", "05_tuning"),
        ("md", "## 3. Baseline vs tuned on fresh splits (RepeatedStratifiedKFold 5×3, seed 2026)\n"
               "Tuning used seed-42 folds; re-scoring every variant on *new* paired splits removes most of the selection "
               "optimism. The Phase 4 default baselines are re-run on these same splits so the comparison is paired "
               "(Phase 4 result files are preserved unchanged)."),
        ("code", """rf_ = pd.read_csv(EXP / "05_rescore_folds.csv")
KEY = ["model", "variant"]
mets = ["macro_f1", "accuracy", "weighted_f1", "macro_precision", "macro_recall", "roc_auc_ovr_macro", "log_loss", "brier", "ece_top_label"]
g = rf_.groupby(KEY, sort=False)
res = g[mets].mean().add_suffix("_mean").join(g[["macro_f1"]].std(ddof=1).add_suffix("_sd")).join(g[["fit_seconds", "complexity"]].mean())
res.to_csv(C.TABLES / "05_baseline_vs_tuned.csv"); display(res.round(4))
def sc(m, v, col="macro_f1", f=rf_):
    return f[(f.model == m) & (f.variant == v)].sort_values(["repeat", "fold"])[col].values
tests = []
for m in MODELS:
    vs = list(rf_[rf_.model == m].variant.unique())
    for a, b in [("tuned_best", "baseline"), ("tuned_1se", "baseline"), ("tuned_1se", "tuned_best")]:
        if a in vs and b in vs:
            for col in ("macro_f1", "log_loss"):
                tests.append({"model": m, "a": a, "b": b, "metric": col, **E.corrected_paired_ttest(sc(m, a, col), sc(m, b, col), n_tr, n_va)})
tests = pd.DataFrame(tests); tests.to_csv(C.TABLES / "05_tuning_paired_tests.csv", index=False); display(tests.round(4))"""),
        ("code", """rep = rf_.groupby(KEY + ["repeat"]).macro_f1.mean().unstack("repeat").round(4)
rep.columns = [f"repeat_{c}" for c in rep.columns]
wins = []
for m in MODELS:
    v = sel[m]["variant"]
    d = sc(m, v) - sc(m, "baseline")
    wins.append({"model": m, "selected": v, "mean_gain": d.mean(), "folds_improved": int((d > 0).sum()), "of": len(d),
                 "repeats_improved": int((rep.loc[(m, v)] > rep.loc[(m, "baseline")]).sum())})
rep.to_csv(C.TABLES / "05_repeat_stability.csv"); display(rep); display(pd.DataFrame(wins).round(4))"""),
        ("code", """fig, ax = plt.subplots(figsize=(7, 3.0))
for i, m in enumerate(MODELS):
    for j, v in enumerate(["baseline", sel[m]["variant"]]):
        r = res.loc[(m, v)]; yy = i + (j - 0.5) * 0.34
        ax.errorbar(r.macro_f1_mean, yy, xerr=r.macro_f1_sd, fmt="o", mfc=MODEL_COLORS[m] if j else "white",
                    mec=MODEL_COLORS[m], color=MODEL_COLORS[m], capsize=3, ms=7)
        ax.text(r.macro_f1_mean + r.macro_f1_sd + 0.004, yy, f"{'tuned' if j else 'default'} {r.macro_f1_mean:.3f}", va="center", fontsize=7.5)
ax.set_yticks(range(3), [NAMES[m] for m in MODELS]); ax.invert_yaxis()
ax.set_xlabel("Macro-F1, mean ± SD over 15 fresh folds (seed 2026)"); ax.grid(axis="y", visible=False)
ax.set_title("Default (open) vs tuned (filled), paired splits")
P.save(fig, "05_baseline_vs_tuned");"""),
        ("md", "## 4. Per-class performance, default vs tuned (pooled OOF, seed-2026 splits)"),
        ("code", """oof = pd.read_csv(EXP / "05_rescore_oof.csv.gz")
pc = E.pooled_per_class(oof, KEY)
pc.to_csv(C.TABLES / "05_per_class_baseline_vs_tuned.csv", index=False)
display(pc.pivot_table(index="class", columns=["model", "variant"], values="f1_mean").reindex(E.LABELS).round(3))
rare = pc[pc["class"].isin(["Stains", "Dirtiness"])][KEY + ["class", "precision_mean", "recall_mean", "f1_mean", "f1_std", "support_mean"]]
rare.to_csv(C.TABLES / "05_rare_classes.csv", index=False); display(rare.round(3))"""),
        ("md", "## 5. Probability calibration\n"
               "For each selected model: uncalibrated vs `CalibratedClassifierCV` with sigmoid (one-vs-rest Platt), isotonic, "
               "and temperature scaling. The calibrator is fitted by an **inner** 5-fold CV inside each outer training fold and "
               "scored on the outer validation fold (same 15 seed-2026 splits), so no validation row influences its own calibrator.\n\n"
               "Pre-registered choice: lowest mean log loss among methods whose macro-F1 is not significantly lower than uncalibrated."),
        ("code", """cal = pd.read_csv(EXP / "05_calibration_folds.csv")
CK = ["model", "calibration"]
cres = cal.groupby(CK, sort=False)[["macro_f1", "accuracy", "log_loss", "brier", "ece_top_label"]].agg(["mean", "std"])
cres.columns = [f"{a}_{b}" for a, b in cres.columns]
cres.to_csv(C.TABLES / "05_calibration_summary.csv"); display(cres.round(4))
def cs(m, meth, col):
    return cal[(cal.model == m) & (cal.calibration == meth)].sort_values(["repeat", "fold"])[col].values
ct = pd.DataFrame([{"model": m, "method": meth, "metric": col, **E.corrected_paired_ttest(cs(m, meth, col), cs(m, "none", col), n_tr, n_va)}
                   for m in MODELS for meth in ("sigmoid", "isotonic", "temperature") for col in ("macro_f1", "log_loss", "brier", "ece_top_label")])
ct.to_csv(C.TABLES / "05_calibration_paired_tests.csv", index=False)
display(ct.pivot_table(index=["model", "method"], columns="metric", values=["mean_diff", "p_value"]).round(4))
cal_choice = {}
for m in MODELS:
    worse = ct[(ct.model == m) & (ct.metric == "macro_f1") & (ct.mean_diff < 0) & (ct.p_value < 0.05)].method.tolist()
    ok = [meth for meth in ("none", "sigmoid", "isotonic", "temperature") if meth not in worse]
    cal_choice[m] = min(ok, key=lambda meth: cres.loc[(m, meth), "log_loss_mean"])
print("calibration chosen per model:", cal_choice)"""),
        ("code", """coof = pd.read_csv(EXP / "05_calibration_oof.csv.gz")
pcols = [f"p_{c}" for c in E.LABELS]
METH_COL = {"none": "#191919", "sigmoid": "#257de0", "isotonic": "#00b894", "temperature": "#f47230"}
fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), sharey=True)
rel_rows = []
for ax, m in zip(axes, MODELS):
    ax.plot([0, 1], [0, 1], color="#c2c2c2", lw=1.2)
    for meth in ("none", "sigmoid", "isotonic", "temperature"):
        o = coof[(coof.model == m) & (coof.calibration == meth)]
        t, ece = E.reliability(o.y_true.values, o[pcols].values, n_bins=10)
        rel_rows.append(t.assign(model=m, calibration=meth))
        strong = meth in ("none", cal_choice[m])
        ax.plot(t.confidence, t.accuracy, marker="o", ms=4 if strong else 3, lw=2.2 if strong else 1, alpha=1 if strong else 0.6,
                ls="--" if meth == "none" else "-", color=METH_COL[meth], label=f"{meth} (ECE {ece:.3f})")
    ax.set_title(NAMES[m]); ax.set_xlabel("Mean predicted confidence (top class)"); ax.legend(fontsize=7.5, loc="upper left")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
axes[0].set_ylabel("Observed accuracy")
fig.suptitle("Top-label reliability diagrams (pooled OOF over 3 repeats; grey line = perfect calibration)", fontsize=11)
fig.tight_layout(); P.save(fig, "05_reliability_diagrams");
pd.concat(rel_rows).to_csv(C.TABLES / "05_reliability_bins.csv", index=False)"""),
        ("text", "05_calibration"),
        ("md", "## 6. Grouped CV robustness (StratifiedGroupKFold by production setting; same splits as Phase 4)\n"
               "Setting is a coarse proxy for plate/batch, so this measures robustness to *unseen settings*, not plate-level generalisation."),
        ("code", """goof = pd.read_csv(EXP / "05_grouped_oof.csv.gz")
gm = E.pooled_macro_f1(goof, KEY).groupby(KEY).pooled_macro_f1.agg(["mean", "std"]).add_prefix("grouped_")
sm = E.pooled_macro_f1(oof, KEY)
sm["variant"] = [("tuned" if v == sel[m]["variant"] else v) for m, v in zip(sm.model, sm.variant)]
sm = sm[sm.variant.isin(["baseline", "tuned"])].groupby(KEY).pooled_macro_f1.agg(["mean", "std"]).add_prefix("stratified_")
gcmp = sm.join(gm); gcmp["drop"] = gcmp.stratified_mean - gcmp.grouped_mean
gcmp.to_csv(C.TABLES / "05_grouped_vs_stratified.csv"); display(gcmp.round(3))
gpc = E.pooled_per_class(goof, KEY); gpc.to_csv(C.TABLES / "05_grouped_per_class.csv", index=False)
display(gpc.pivot_table(index="class", columns=["model", "variant"], values="f1_mean").reindex(E.LABELS).round(3))"""),
        ("md", "## 7. Error analysis: Pastry / Bumps / Other_Faults\nOut-of-fold predictions of each tree candidate with its chosen calibration (seed-2026 splits)."),
        ("code", """THREE = ["Pastry", "Bumps", "Other_Faults"]
def final_oof(m):
    o = coof[(coof.model == m) & (coof.calibration == cal_choice[m])].copy()
    o["conf"] = o[pcols].max(axis=1); o["correct"] = o.y_true == o.y_pred
    return o
for m in ("rf", "lgbm"):
    o = final_oof(m)
    cm = pd.crosstab(o.y_true, o.y_pred).reindex(index=E.LABELS, columns=E.LABELS, fill_value=0) / o.repeat.nunique()
    within = cm.loc[THREE, THREE].values.sum() - np.trace(cm.loc[THREE, THREE].values)
    print(f"{NAMES[m]} ({cal_choice[m]}): errors/repeat {(~o.correct).sum() / 3:.0f}, within Pastry/Bumps/Other {within:.0f} "
          f"| median confidence correct {o[o.correct].conf.median():.3f} vs wrong {o[~o.correct].conf.median():.3f}")
    cm.round(1).to_csv(C.TABLES / f"05_confusion_counts_{m}.csv")
display(cm.round(1))"""),
        ("code", """# Is the confusion an overlap in the measured feature space?  10-NN label agreement on training rows
# (analysis only; log10 + standardised 23 features, scaler fitted on the training rows).
from sklearn.neighbors import NearestNeighbors
Z = F.build_preprocessor("linear", "reduced").fit_transform(X).values
idx = NearestNeighbors(n_neighbors=11).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
lab = y.to_numpy(dtype=str)
nbr = pd.DataFrame({"row_id": X.index, "knn_same_label": (lab[idx] == lab[:, None]).mean(axis=1)})
pos = {rid: i for i, rid in enumerate(X.index)}
o = final_oof("lgbm"); r0 = o[o.repeat == 0].merge(nbr, on="row_id")
knn_tab = r0.groupby(["y_true", "correct"]).knn_same_label.agg(["median", "mean", "size"]).reindex(
    pd.MultiIndex.from_product([E.LABELS, [True, False]], names=["y_true", "correct"])).dropna()
knn_tab.to_csv(C.TABLES / "05_knn_label_agreement.csv"); display(knn_tab.round(3))
w = r0[(~r0.correct) & r0.y_true.isin(THREE) & r0.y_pred.isin(THREE)]
pred_share = np.array([(lab[idx[pos[rid]]] == p).mean() for rid, p in zip(w.row_id, w.y_pred)])
print(f"{len(w)} misclassified rows inside the trio (repeat 0): median share of 10 nearest neighbours with the PREDICTED label "
      f"{np.median(pred_share):.2f} vs with the TRUE label {w.knn_same_label.median():.2f}")"""),
        ("code", """# Selective prediction: route low-confidence plates to a human inspector (OOF, final candidate)
thr = np.round(np.arange(0.30, 0.96, 0.05), 2)
FINAL_TREE = "lgbm"
o = final_oof(FINAL_TREE)
sp = []
for t in thr:
    keep = o.conf >= t
    sp.append({"threshold": t, "coverage": keep.mean(), "accuracy_auto": o[keep].correct.mean(),
               "macro_f1_auto": E.fold_metrics(o[keep].y_true, o[keep].y_pred)["macro_f1"]})
sp = pd.DataFrame(sp); sp.to_csv(C.TABLES / "05_selective_prediction.csv", index=False); display(sp.round(3))
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(sp.coverage, sp.accuracy_auto, marker="o", ms=4, color="#257de0", label="accuracy (auto-sorted)")
ax.plot(sp.coverage, sp.macro_f1_auto, marker="o", ms=4, color="#f47230", label="macro-F1 (auto-sorted)")
for _, r in sp.iloc[::2].iterrows():
    ax.annotate(f"≥{r.threshold:.2f}", (r.coverage, r.accuracy_auto), textcoords="offset points", xytext=(3, 6), fontsize=7)
ax.invert_xaxis(); ax.set_xlabel("Coverage: share of defects sorted automatically"); ax.set_ylabel("Score")
ax.set_title("Selective prediction: confidence threshold vs quality (OOF)"); ax.legend(fontsize=8)
P.save(fig, "05_selective_prediction");"""),
        ("text", "05_errors"),
        ("md", "## 8. Final model selection (rule fixed in Phase 3, §8)"),
        ("code", """rows = {}
for m in MODELS:
    ch = cal_choice[m]
    rows[m] = {"tuned config": sel[m]["variant"], "calibration": ch,
               "macro_f1": cres.loc[(m, ch), "macro_f1_mean"], "macro_f1_sd": cres.loc[(m, ch), "macro_f1_std"],
               "log_loss": cres.loc[(m, ch), "log_loss_mean"], "brier": cres.loc[(m, ch), "brier_mean"],
               "ece": cres.loc[(m, ch), "ece_top_label_mean"],
               "grouped_macro_f1": gcmp.loc[(m, "tuned"), "grouped_mean"], "grouped_drop": gcmp.loc[(m, "tuned"), "drop"],
               "capacity": T.capacity(m, {"clf__" + k: v for k, v in sel[m]["params"].items()})}
final = pd.DataFrame(rows).T
final.to_csv(C.TABLES / "05_final_candidates.csv"); display(final)
t_lr = E.corrected_paired_ttest(cs("lgbm", cal_choice["lgbm"], "macro_f1"), cs("rf", cal_choice["rf"], "macro_f1"), n_tr, n_va)
t_ll = E.corrected_paired_ttest(cs("lgbm", cal_choice["lgbm"], "log_loss"), cs("rf", cal_choice["rf"], "log_loss"), n_tr, n_va)
print("LightGBM - RF macro-F1:", {k: round(v, 4) for k, v in t_lr.items()})
print("LightGBM - RF log loss:", {k: round(v, 4) for k, v in t_ll.items()})"""),
        ("text", "05_recommendation"),
    ]
