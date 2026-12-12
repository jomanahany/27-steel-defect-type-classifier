"""Cells of notebooks/06_Final_Evaluation_and_Explainability.ipynb.
Test predictions, bootstrap and SHAP values are produced ONCE by scripts/run_phase6.py; this notebook only reads them."""


def cells(SETUP: str) -> list[tuple[str, str]]:
    return [
        ("text", "06_intro"),
        ("code", SETUP + """
import json, joblib
from scipy.stats import spearmanr
from steel_defects import validation as V, evaluation as E
EXP, MOD = C.PROJECT_ROOT / "reports" / "experiments", C.PROJECT_ROOT / "models"
NAMES = {"logreg": "Logistic Regression", "rf": "Random Forest", "lgbm": "LightGBM"}
MODELS = ("lgbm", "rf", "logreg")
pcols = [f"p_{c}" for c in E.LABELS]
plan = json.loads((EXP / "06_evaluation_plan.json").read_text())
card = json.loads((MOD / "model_card.json").read_text())
print("Plan written:", plan["written"]); print(json.dumps({k: plan[k] for k in ("final_model", "test_use", "uncertainty", "comparison")}, indent=1))
print("Model file sha256:", card["sha256"][:16], "| params:", card["params"])
pred = pd.read_csv(EXP / "06_test_predictions.csv")
bs = pd.read_csv(EXP / "06_bootstrap.csv.gz")
print("test rows:", pred.row_id.nunique(), "| class counts:", pred[pred.model == "lgbm"].y_true.value_counts().reindex(E.LABELS).to_dict())"""),
        ("md", "## 1. Test-set performance with 95 % bootstrap intervals\nPoint estimate on the 389 test rows; interval = 2.5th–97.5th percentile of 2,000 bootstrap resamples of test rows."),
        ("code", """MET = ["macro_f1", "accuracy", "weighted_f1", "log_loss", "brier", "ece_top_label"]
rows = []
for m in MODELS:
    g = pred[pred.model == m]
    pt = E.fold_metrics(g.y_true.values, g.y_pred.values, g[pcols].values)
    b = bs[bs.model == m]
    rows.append({"model": m, "role": g.role.iloc[0], **{k: pt[k] for k in MET + ["macro_precision", "macro_recall", "roc_auc_ovr_macro"]},
                 **{f"{k}_lo": b[k].quantile(0.025) for k in MET}, **{f"{k}_hi": b[k].quantile(0.975) for k in MET}})
test_tab = pd.DataFrame(rows).set_index("model")
test_tab.to_csv(C.TABLES / "06_test_metrics.csv")
show = pd.DataFrame({k: [f"{test_tab.loc[m, k]:.3f} [{test_tab.loc[m, k + '_lo']:.3f}, {test_tab.loc[m, k + '_hi']:.3f}]" for m in MODELS]
                     for k in MET}, index=[NAMES[m] for m in MODELS])
display(show)
display(test_tab[["macro_precision", "macro_recall", "roc_auc_ovr_macro"]].round(3))"""),
        ("md", "### Test vs cross-validation estimate\nCV = same pipelines (tuned + temperature) on the 15 seed-2026 folds of the training set (Phase 5). Pre-registered consistency check: test inside CV mean ± 2 SD."),
        ("code", """cal = pd.read_csv(EXP / "05_calibration_folds.csv")
cvs = cal[cal.calibration == "temperature"].groupby("model")
cmp_rows = []
for m in MODELS:
    for k in ("macro_f1", "accuracy", "log_loss", "brier"):
        mu, sd = cvs[k].mean()[m], cvs[k].std()[m]
        t = test_tab.loc[m, k]
        cmp_rows.append({"model": m, "metric": k, "cv_mean": mu, "cv_sd": sd, "test": t, "test_minus_cv": t - mu,
                         "within_2sd": abs(t - mu) <= 2 * sd})
cv_vs_test = pd.DataFrame(cmp_rows); cv_vs_test.to_csv(C.TABLES / "06_cv_vs_test.csv", index=False)
display(cv_vs_test.round(4))"""),
        ("code", """fig, ax = plt.subplots(figsize=(7, 2.9))
COL = {"logreg": "#257de0", "rf": "#00b894", "lgbm": "#f47230"}
for i, m in enumerate(MODELS):
    c = cv_vs_test.query("model == @m and metric == 'macro_f1'").iloc[0]
    ax.errorbar(c.cv_mean, i - 0.15, xerr=2 * c.cv_sd, fmt="o", mfc="white", mec=COL[m], color=COL[m], capsize=3, ms=7)
    r = test_tab.loc[m]
    ax.errorbar(r.macro_f1, i + 0.15, xerr=[[r.macro_f1 - r.macro_f1_lo], [r.macro_f1_hi - r.macro_f1]], fmt="o",
                color=COL[m], capsize=3, ms=7)
    ax.text(r.macro_f1_hi + 0.004, i + 0.15, f"test {r.macro_f1:.3f}", va="center", fontsize=7.5)
    ax.text(c.cv_mean + 2 * c.cv_sd + 0.004, i - 0.15, f"CV {c.cv_mean:.3f}", va="center", fontsize=7.5)
ax.set_yticks(range(3), [NAMES[m] for m in MODELS]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("Macro-F1  (open: CV mean ± 2 SD;  filled: test with 95 % bootstrap CI)")
ax.set_title("Test result vs cross-validation expectation")
P.save(fig, "06_test_vs_cv");"""),
        ("md", "### Paired differences on the test set (same bootstrap resamples)"),
        ("code", """w = bs.pivot_table(index="b", columns="model", values=["macro_f1", "log_loss"])
diffs = []
for a, b_ in (("lgbm", "rf"), ("lgbm", "logreg"), ("rf", "logreg")):
    for k in ("macro_f1", "log_loss"):
        d = w[k][a] - w[k][b_]
        pt = test_tab.loc[a, k] - test_tab.loc[b_, k]
        diffs.append({"a": a, "b": b_, "metric": k, "diff": pt, "ci_lo": d.quantile(0.025), "ci_hi": d.quantile(0.975),
                      "share_a_better": float((d > 0).mean() if k == "macro_f1" else (d < 0).mean())})
diffs = pd.DataFrame(diffs); diffs.to_csv(C.TABLES / "06_test_paired_differences.csv", index=False); display(diffs.round(4))"""),
        ("md", "## 2. Per-class performance of the final model (test)"),
        ("code", """g = pred[pred.model == "lgbm"]
pc = E.per_class_table(g.y_true.values, g.y_pred.values)
b = bs[bs.model == "lgbm"]
pc["f1_ci"] = [f"[{b['f1_' + c].quantile(0.025):.2f}, {b['f1_' + c].quantile(0.975):.2f}]" for c in pc.index]
cvpc = pd.read_csv(C.TABLES / "05_per_class_baseline_vs_tuned.csv").query("model == 'lgbm' and variant == 'tuned_best'").set_index("class")
pc["cv_f1"] = cvpc.f1_mean.reindex(pc.index)
pc.to_csv(C.TABLES / "06_test_per_class.csv"); display(pc.round(3))"""),
        ("code", """from sklearn.metrics import confusion_matrix
cm = confusion_matrix(g.y_true, g.y_pred, labels=E.LABELS)
cmn = cm / cm.sum(axis=1, keepdims=True)
pd.DataFrame(cm, index=E.LABELS, columns=E.LABELS).to_csv(C.TABLES / "06_test_confusion_counts.csv")
fig, ax = plt.subplots(figsize=(6.2, 5.0))
ax.imshow(cmn, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#0f4a96"]), vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        if cm[i, j]:
            ax.text(j, i, f"{cm[i, j]}\\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=7.5, color="white" if cmn[i, j] > 0.55 else "#191919")
short = [l.replace("_", " ").replace("Other Faults", "Other") for l in E.LABELS]
ax.set_xticks(range(7), short, rotation=35, ha="right"); ax.set_yticks(range(7), short); ax.grid(False)
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Final model on the test set (count and row %)")
P.save(fig, "06_test_confusion");"""),
        ("md", "## 3. Probability reliability on the test set"),
        ("code", """fig, ax = plt.subplots(figsize=(4.8, 4.4))
ax.plot([0, 1], [0, 1], color="#c2c2c2", lw=1.2)
rel_rows = []
for m in MODELS:
    gm = pred[pred.model == m]
    t, ece = E.reliability(gm.y_true.values, gm[pcols].values, n_bins=10)
    t = t[t.n >= 5]; rel_rows.append(t.assign(model=m))
    ax.plot(t.confidence, t.accuracy, marker="o", ms=4, lw=2.2 if m == "lgbm" else 1.1, color=COL[m], label=f"{NAMES[m]} (ECE {ece:.3f})")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Mean predicted confidence (top class)"); ax.set_ylabel("Observed accuracy")
ax.set_title("Reliability on the test set (bins with n ≥ 5)"); ax.legend(fontsize=7.5, loc="upper left")
P.save(fig, "06_test_reliability");
pd.concat(rel_rows).to_csv(C.TABLES / "06_test_reliability_bins.csv", index=False)"""),
        ("md", "## 4. Robustness: test rows from production settings never seen in training (descriptive, small n)"),
        ("code", """sub = []
for m in MODELS:
    for flag, gg in pred[pred.model == m].groupby("unseen_setting"):
        sub.append({"model": m, "unseen_setting": flag, "n": len(gg), "accuracy": (gg.y_true == gg.y_pred).mean(),
                    "classes_present": gg.y_true.nunique()})
sub = pd.DataFrame(sub); sub.to_csv(C.TABLES / "06_test_unseen_settings.csv", index=False); display(sub.round(3))
print(pred[(pred.model == "lgbm") & pred.unseen_setting].y_true.value_counts().to_dict())"""),
        ("md", "## 5. Selective prediction on the test set (descriptive; thresholds were not chosen here)"),
        ("code", """g = pred[pred.model == "lgbm"].copy()
g["conf"] = g[pcols].max(axis=1); g["correct"] = g.y_true == g.y_pred
sp = []
for t in (0.0, 0.5, 0.6, 0.7, 0.8):
    k = g.conf >= t
    sp.append({"threshold": t, "coverage": k.mean(), "n_auto": int(k.sum()), "accuracy_auto": g[k].correct.mean(),
               "macro_f1_auto": E.fold_metrics(g[k].y_true, g[k].y_pred)["macro_f1"]})
sp = pd.DataFrame(sp); sp.to_csv(C.TABLES / "06_test_selective_prediction.csv", index=False); display(sp.round(3))
cvsp = pd.read_csv(C.TABLES / "05_selective_prediction.csv"); display(cvsp[cvsp.threshold.isin([0.5, 0.6, 0.7, 0.8])].round(3))"""),
        ("text", "06_test_findings"),
        ("md", "## 6. Explainability (SHAP)\nValues are **tempered log-odds contributions**: for each of the 5 calibrated LightGBM sub-models, TreeSHAP of the raw class score × that sub-model's inverse temperature, averaged. First check that this explanation is faithful to the probabilities the model actually outputs."),
        ("code", """S = np.load(EXP / "06_shap_values.npz", allow_pickle=True)
feat = list(S["test_features"])
sv_te, lg_te, sv_tr = S["test_shap"], S["test_logit"], S["train_shap"]
test_ids = S["test_row_id"]
g = pred[pred.model == "lgbm"].set_index("row_id").loc[test_ids]
p_model = g[pcols].values
p_expl = np.exp(lg_te - lg_te.max(1, keepdims=True)); p_expl /= p_expl.sum(1, keepdims=True)
fid = {"argmax_agreement": float((p_model.argmax(1) == p_expl.argmax(1)).mean()),
       "max_abs_prob_diff": float(np.abs(p_model - p_expl).max()), "mean_abs_prob_diff": float(np.abs(p_model - p_expl).mean())}
print("fidelity of mean-tempered-logit explanation to the calibrated probabilities:", {k: round(v, 4) for k, v in fid.items()})
# additivity: base + sum(shap) == logit
base = lg_te - sv_te.sum(1)
print("additivity: per-class base value spread across rows (should be ~0):", float(np.ptp(base, axis=0).max()).__round__(6))
json.dump(fid, open(C.TABLES / "06_shap_fidelity.json", "w"), indent=1)"""),
        ("code", """imp_cls = pd.DataFrame(np.abs(sv_te).mean(0), index=feat, columns=E.LABELS)
imp = imp_cls.mean(axis=1).sort_values(ascending=False)
imp_tr = pd.DataFrame(np.abs(sv_tr).mean(0), index=feat, columns=E.LABELS).mean(axis=1)
rho = spearmanr(imp, imp_tr.reindex(imp.index)).statistic
print(f"Global importance ranking, test vs training rows: Spearman rho = {rho:.3f}")
imp_cls.assign(mean_all=imp_cls.mean(axis=1)).sort_values("mean_all", ascending=False).to_csv(C.TABLES / "06_shap_importance.csv")
top = imp.index[:15][::-1]
fig, ax = plt.subplots(figsize=(7, 4.6))
left = np.zeros(len(top))
for c in E.LABELS:
    v = imp_cls.loc[top, c].values / len(E.LABELS)
    ax.barh(range(len(top)), v, left=left, color=P.CLASS_COLORS[c], height=0.7, label=c.replace("_", " "), edgecolor="white", linewidth=0.6)
    left += v
ax.set_yticks(range(len(top)), top); ax.grid(axis="y", visible=False)
ax.set_xlabel("Mean |SHAP| averaged over classes (tempered log-odds), split by class")
ax.set_title("Global feature importance, final model (test rows, top 15)")
ax.legend(fontsize=7, ncol=2, loc="lower right")
P.save(fig, "06_shap_global");"""),
        ("code", """H = imp_cls.loc[imp.index[:12]]
fig, ax = plt.subplots(figsize=(7.6, 4.6))
im = ax.imshow(H.values, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#84b9f3", "#0f4a96"]), aspect="auto")
ax.set_xticks(range(7), [c.replace("_", " ") for c in E.LABELS], rotation=30, ha="right"); ax.set_yticks(range(len(H)), H.index)
for i in range(H.shape[0]):
    for j in range(7):
        v = H.values[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.6 * H.values.max() else "#191919")
ax.grid(False); ax.set_title("Per-class importance: mean |SHAP| for each class score (test rows)")
fig.colorbar(im, ax=ax, fraction=0.035).outline.set_visible(False)
P.save(fig, "06_shap_per_class");
print("top 3 features per class:"); display(pd.DataFrame({c: imp_cls[c].sort_values(ascending=False).index[:3] for c in E.LABELS}).T)"""),
        ("md", "### How much does the model rely on production-setting variables?\nPhase 3 showed that the setting (conveyor length × plate thickness × steel type) alone predicts the class well under random splits (0.67) but not across settings (0.07). Share of each class's total |SHAP| carried by these 3 variables:"),
        ("code", """SETTING = ["Length_of_Conveyer", "Steel_Plate_Thickness", "TypeOfSteel_A300"]
share = (imp_cls.loc[SETTING].sum() / imp_cls.sum()).rename("setting_share")
share_tr = pd.DataFrame(np.abs(sv_tr).mean(0), index=feat, columns=E.LABELS)
share = pd.concat([share, (share_tr.loc[SETTING].sum() / share_tr.sum()).rename("setting_share_train")], axis=1)
share.loc["all classes"] = [imp_cls.loc[SETTING].values.sum() / imp_cls.values.sum(), share_tr.loc[SETTING].values.sum() / share_tr.values.sum()]
share.to_csv(C.TABLES / "06_shap_setting_share.csv"); display(share.round(3))
print(f"3 of {len(feat)} features = {3 / len(feat):.0%} of inputs")"""),
        ("code", """# Direction of effects: beeswarm-style plots for the three hardest classes (colour = feature value rank)
from scipy.stats import rankdata
Xte = data.train_test_frames(data.load_dataset())[1].loc[test_ids, feat]
cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("lh", ["#257de0", "#d9d9d9", "#f47230"])
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=False)
fig.subplots_adjust(wspace=0.62)
rng = np.random.default_rng(0)
for ax, c in zip(axes, ["Pastry", "Bumps", "Other_Faults"]):
    j = E.LABELS.index(c)
    order = imp_cls[c].sort_values(ascending=False).index[:8][::-1]
    for k, f in enumerate(order):
        x = sv_te[:, feat.index(f), j]
        col = (rankdata(Xte[f]) - 1) / (len(Xte) - 1)
        ax.scatter(x, k + rng.uniform(-0.28, 0.28, len(x)), c=col, cmap=cmap, s=7, alpha=0.8, linewidths=0)
    ax.axvline(0, color="#666666", lw=0.8); ax.set_yticks(range(len(order)), order); ax.grid(axis="y", visible=False)
    ax.set_title(f"{c.replace('_', ' ')} score"); ax.set_xlabel("SHAP value (tempered log-odds)")
sm = plt.cm.ScalarMappable(cmap=cmap); cb = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.01)
cb.set_ticks([0, 1], labels=["low", "high"]); cb.set_label("feature value (rank)"); cb.outline.set_visible(False)
fig.suptitle("How the top features push the scores of the most-confused classes (test rows)", fontsize=11)
P.save(fig, "06_shap_direction_trio");"""),
        ("md", "### Local explanations\nThree test plates chosen by a fixed rule (not cherry-picked for appearance): the most confident correct Dirtiness prediction, the most confident correct Pastry prediction, and the most confident error between Bumps and Other_Faults."),
        ("code", """g = pred[pred.model == "lgbm"].set_index("row_id").loc[test_ids].copy()
g["conf"] = g[pcols].max(axis=1)
def pick(mask):
    return g[mask].conf.idxmax()
cases = {"Correct Dirtiness": pick((g.y_true == "Dirtiness") & (g.y_pred == "Dirtiness")),
         "Correct Pastry": pick((g.y_true == "Pastry") & (g.y_pred == "Pastry")),
         "Error Bumps/Other": pick(g.y_true.isin(["Bumps", "Other_Faults"]) & g.y_pred.isin(["Bumps", "Other_Faults"]) & (g.y_true != g.y_pred))}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
local_rows = []
for ax, (title, rid) in zip(axes, cases.items()):
    i = list(test_ids).index(rid); r = g.loc[rid]; j = E.LABELS.index(r.y_pred)
    contrib = pd.Series(sv_te[i, :, j], index=feat)
    topk = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:8])[::-1]
    ax.barh(range(len(topk)), topk.values, color=["#f47230" if v > 0 else "#257de0" for v in topk.values], height=0.65)
    ax.set_yticks(range(len(topk)), [f"{f} = {Xte.loc[rid, f]:.3g}" for f in topk.index], fontsize=7.5)
    ax.axvline(0, color="#666666", lw=0.8); ax.grid(axis="y", visible=False)
    ax.set_title(f"{title}\\ntrue {r.y_true}, predicted {r.y_pred} (p = {r.conf:.2f})", fontsize=9)
    ax.set_xlabel(f"contribution to the {r.y_pred} score")
    local_rows.append({"case": title, "row_id": rid, "y_true": r.y_true, "y_pred": r.y_pred, "confidence": r.conf,
                       **{f"p_{c}": r[f"p_{c}"] for c in E.LABELS}})
fig.suptitle("Local SHAP explanations (orange pushes toward the predicted class, blue away; top 8 features)", fontsize=11)
fig.tight_layout(); P.save(fig, "06_shap_local");
pd.DataFrame(local_rows).to_csv(C.TABLES / "06_shap_local_cases.csv", index=False); display(pd.DataFrame(local_rows).round(3))"""),
        ("md", "### Agreement with the interpretable reference (Logistic Regression)\nLR coefficients are on standardised (log10 where skewed) features, averaged over its 5 calibrated sub-models and multiplied by their inverse temperatures; |coef| × feature SD in the model's input space = 1. Compared per class by rank correlation with LightGBM mean |SHAP|."),
        ("code", """lr = joblib.load(MOD / "logreg_temperature.joblib")
coefs = []
for cc in lr.calibrated_classifiers_:
    clf = cc.estimator[-1]; beta = float(cc.calibrators[0].beta_)
    names = list(cc.estimator[:-1].get_feature_names_out()) if hasattr(cc.estimator[:-1], "get_feature_names_out") else list(clf.feature_names_in_)
    order = [list(lr.classes_).index(c) for c in E.LABELS]
    coefs.append(pd.DataFrame(beta * clf.coef_[order].T, index=names, columns=E.LABELS))
coef = sum(coefs) / len(coefs)
coef.index = [n.split("__")[-1] for n in coef.index]
coef.to_csv(C.TABLES / "06_logreg_coefficients.csv")
print("non-zero coefficients (L1):", int((coef.abs() > 1e-8).values.sum()), "of", coef.size)
agree = pd.DataFrame({c: {"spearman_rho": spearmanr(imp_cls[c], coef[c].abs().reindex(imp_cls.index)).statistic,
                          "lgbm_top3": ", ".join(imp_cls[c].sort_values(ascending=False).index[:3]),
                          "logreg_top3": ", ".join(coef[c].abs().sort_values(ascending=False).index[:3])} for c in E.LABELS}).T
agree.to_csv(C.TABLES / "06_shap_vs_logreg.csv"); display(agree)
gl = spearmanr(imp, coef.abs().mean(axis=1).reindex(imp.index)).statistic
print(f"global rank agreement (mean |SHAP| vs mean |coef|): rho = {gl:.3f}")"""),
        ("text", "06_xai_findings"),
        ("text", "06_conclusion"),
    ]
