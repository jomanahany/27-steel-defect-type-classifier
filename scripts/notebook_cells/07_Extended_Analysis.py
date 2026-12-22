# %% [markdown]
# # 07 · Extended analysis (beyond the requirements)
# This notebook adds work that the course did not ask for, following the teaching assistant's suggestions:
# 1. **Comparing many models** with several methods: ten algorithms on identical folds, a Friedman test with a
#    Nemenyi critical-difference ranking, per-fault scores, ROC and precision-recall curves, error overlap, and
#    McNemar tests on the recorded test predictions.
# 2. **Cross-validation, before and after:** what a single train/validation split would have told us, against
#    repeated cross-validation; and learning curves.
# 3. **More explainable AI:** feature-group ablation, permutation importance (single and grouped) checked against
#    SHAP, a readable surrogate decision tree, and a map of the SHAP space that shows *why* some faults are easy.
# 4. **Where the model is good and where it is not:** accuracy by steel type, thickness, size, position, setting
#    frequency and confidence, in cross-validation and on the test set.
#
# The computations are in `scripts/run_extras.py`. **Nothing here changes the deployed model**, its features, its
# calibration or its threshold. The test set is only used to *describe* the fixed model.
# %%
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.manifold import TSNE
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from steel_defects import config as SC, plotting as SP
from run_extras import GROUPS

C = SimpleNamespace(EXPERIMENTS=ROOT / "reports" / "experiments", CLASSES=list(SC.TARGETS), SEED=SC.RANDOM_STATE,
                    CLASS_LABELS={c: c.replace("_", " ") for c in SC.TARGETS})


def _save(fig, name):
    return SP.save(fig, name)


def _heatmap(ax, values, rows, cols, fmt="{:.2f}", cmap=None, vmin=0, vmax=None, fontsize=8):
    cmap = cmap or P.HEAT
    im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    if fmt:
        for i in range(len(rows)):
            for j in range(len(cols)):
                r, g, b, _ = im.cmap(im.norm(values[i][j]))
                ax.text(j, i, fmt.format(values[i][j]), ha="center", va="center", fontsize=fontsize,
                        color=SP.INK if .3 * r + .59 * g + .11 * b > .55 else "white")
    return im


P = SimpleNamespace(INK=SP.INK, MUTED=SP.INK2, ACCENT="#c8500f", STEEL="#7d8a96", CLASS_COLORS=SP.CLASS_COLORS,
                    HEAT=LinearSegmentedColormap.from_list("steel", ["#ffffff", "#f4b48e", "#c8500f", "#6b2706"]),
                    DIVERGING=SP.DIVERGING, save=_save, heatmap=_heatmap)
pd.set_option("display.width", 170, "display.precision", 3)
plt.rcParams.update({"figure.constrained_layout.use": True, "axes.titlelocation": "left"})


def read(name):
    return pd.read_csv(C.EXPERIMENTS / name)


def facts(name):
    return json.loads((C.EXPERIMENTS / name).read_text(encoding="utf-8"))


LABEL = C.CLASS_LABELS
oof = read("05_calibration_oof.csv.gz").query("model == 'lgbm' and calibration == 'temperature'")
cls = np.asarray(C.CLASSES)
PCOLS = [f"p_{c}" for c in C.CLASSES]
# %% [markdown]
# ## 1. Ten algorithms on the same 15 folds
# All models see the same 23 features and the same 5 × 3 stratified folds (seed 42), so every comparison is
# paired. The three main models use their tuned settings without calibration; the seven extra models use sensible
# library defaults (with class weights where available). The extra models were **not tuned**, so this is a broad
# screen, not a tuned contest.
# %%
s = read("07_benchmark_summary.csv")
s[["model", "description", "macro_f1", "macro_f1_sd", "accuracy", "log_loss", "roc_auc", "fit_seconds", "mean_rank",
   "diff_vs_lgbm", "p_vs_lgbm"]]
# %%
s2 = s.iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.5, 4.4))
for i, r in s2.iterrows():
    main = r.model == "LightGBM"
    ax.errorbar(r.macro_f1, i, xerr=r.macro_f1_sd, fmt="o", color=P.ACCENT if main else P.STEEL, capsize=3, ms=7)
    ax.text(r.macro_f1 + r.macro_f1_sd + .008, i, f"{r.macro_f1:.3f}", va="center", fontsize=8, color=P.INK)
ax.set(yticks=range(len(s2)), yticklabels=s2.model, xlabel="cross-validated macro-F1 (mean ± SD over 15 folds)",
       title="Boosted and bagged trees lead; LightGBM is first", xlim=(0, 1))
P.save(fig, "07_benchmark")
# %% [markdown]
# ### Is the ranking real? Friedman test and Nemenyi critical difference
# The Friedman test asks whether all models rank equally across folds. If not, two models whose mean ranks differ
# by less than the **critical difference (CD)** cannot be told apart. Folds share training rows, so these p-values
# are somewhat optimistic; the corrected t-tests in the table above are the conservative check.
# %%
bf = facts("07_benchmark_facts.json")
print(f"Friedman chi² = {bf['friedman_chi2']:.1f}, p = {bf['friedman_p']:.2g}; Nemenyi CD = {bf['nemenyi_cd']:.2f} ranks")
ranks = pd.Series(bf["mean_ranks"]).sort_values()
fig, ax = plt.subplots(figsize=(7.5, 3.8))
y = np.arange(len(ranks))[::-1]
ax.scatter(ranks, y, color=[P.ACCENT if n == "LightGBM" else P.STEEL for n in ranks.index], s=45, zorder=3)
best = ranks.iloc[0]
ax.axvspan(best, best + bf["nemenyi_cd"], color=P.ACCENT, alpha=.12, lw=0,
           label=f"within one CD of the best ({bf['nemenyi_cd']:.2f} ranks)")
ax.set(yticks=y, yticklabels=ranks.index, xlabel="mean rank over 15 folds (1 = best)",
       title="Models inside the shaded band are not significantly worse than the best")
ax.legend(loc="upper right")
P.save(fig, "07_critical_difference")
# %% [markdown]
# ### Which model is good at which fault?
# %%
pc = read("07_benchmark_per_class.csv").pivot(index="model", columns="fault", values="f1")
pc = pc.loc[s.model, C.CLASSES]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
P.heatmap(ax, pc.to_numpy(), pc.index, [LABEL[c] for c in C.CLASSES], vmax=1)
ax.set(title="F1 by fault and model (pooled out-of-fold)")
P.save(fig, "07_benchmark_per_class")
pc.round(2)
# %% [markdown]
# Every reasonable model finds Z-scratch, K-scratch and Stains easy, and every model struggles with Pastry, Bumps and
# Other faults. The difficulty is in the **data**, not in one algorithm's weakness. Trees gain most on Dirtiness and
# Pastry, where interactions with the production setting matter.
#
# ### Do the models make the same mistakes?
# %%
ov = read("07_error_overlap.csv").pivot(index="a", columns="b", values="shared_error_share")
order = ["LightGBM", "Random Forest", "Extra Trees", "SVM (RBF kernel)", "Neural network (MLP)", "Logistic Regression"]
ov = ov.loc[order, order]
fig, ax = plt.subplots(figsize=(6.4, 4.6))
P.heatmap(ax, ov.to_numpy(), order, order, vmax=1)
ax.set(title="Shared errors: of the plates either model gets wrong,\nthe share both get wrong")
P.save(fig, "07_error_overlap")
print(f"Plates that all six models get wrong: {bf['all_top_wrong_share']:.1%}. "
      f"Accuracy if any of LightGBM / RF / SVM were right (oracle): {bf['oracle_accuracy_top3']:.1%}")
# %% [markdown]
# The tree models share most of their errors, so averaging them (soft voting) adds little; this is why the
# voting ensemble does not beat LightGBM. A core of plates is wrong for **every** model: these are the ambiguous
# Bumps/Other faults/Pastry plates.
#
# ### ROC and precision-recall curves per fault (final LightGBM, cross-validation)
# %%
first = oof[oof.repeat == 0]
yy, proba = first.y_true.to_numpy(), first[PCOLS].to_numpy()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4.2))
for c in C.CLASSES:
    j, t = list(cls).index(c), yy == c
    fpr, tpr, _ = roc_curve(t, proba[:, j])
    pr, rc, _ = precision_recall_curve(t, proba[:, j])
    col = P.CLASS_COLORS[c]
    a1.plot(fpr, tpr, color=col, lw=2, label=f"{LABEL[c]} {roc_auc_score(t, proba[:, j]):.3f}")
    a2.plot(rc, pr, color=col, lw=2, label=f"{LABEL[c]} {average_precision_score(t, proba[:, j]):.3f}")
a1.plot([0, 1], [0, 1], ls="--", color=P.MUTED, lw=1)
a1.set(title="ROC (one fault vs the rest), AUC", xlabel="false-positive rate", ylabel="true-positive rate")
a2.set(title="Precision-recall, average precision", xlabel="recall", ylabel="precision")
a1.legend(fontsize=8, loc="lower right")
a2.legend(fontsize=8, loc="lower left")
P.save(fig, "07_roc_pr")
# %% [markdown]
# ROC-AUC is above 0.9 for every fault, which looks excellent, but precision-recall shows the real picture for the
# hard classes: Other faults and Bumps have much lower average precision. For imbalanced data, the PR curve is the
# more honest view.
#
# ### McNemar tests on the recorded test predictions
# A paired test on the 389 test plates: of the plates where exactly one of two models is right, is the split 50/50?
# %%
read("07_mcnemar.csv")
# %% [markdown]
# LightGBM and Random Forest are **not** significantly different on the test plates (p ≈ 0.73), which agrees with
# the bootstrap interval in notebook 06. Both trees beat Logistic Regression (p < 0.05).
#
# ## 2. Cross-validation, before and after
# ### What would a single train/validation split have told us?
# Before cross-validation, a project typically scores a model on **one** random 80/20 split. We repeated that
# 30 times with different seeds and compared the spread with the 5 × 3 cross-validation estimate.
# %%
h = read("07_holdout_vs_cv.csv")
names = {"logreg": "Logistic Regression", "rf": "Random Forest", "lgbm": "LightGBM"}
single = h[h.scheme == "single split"].pivot(index="split", columns="model", values="macro_f1")
cvf = h[h.scheme == "cv fold"].groupby("model").macro_f1.agg(["mean", "std"])
fig, ax = plt.subplots(figsize=(7.5, 3.4))
rng = np.random.default_rng(0)
for i, m in enumerate(["logreg", "rf", "lgbm"]):
    ax.scatter(single[m], i + rng.uniform(-.12, .12, len(single)), s=16, color=P.STEEL, alpha=.8,
               label="one random 80/20 split (30 seeds)" if i == 0 else None)
    ax.errorbar(cvf.loc[m, "mean"], i + .32, xerr=cvf.loc[m, "std"] / np.sqrt(15), fmt="D", color=P.ACCENT, capsize=3,
                label="5 × 3 cross-validation, mean ± SE" if i == 0 else None)
ax.set(yticks=range(3), yticklabels=[names[m] for m in ["logreg", "rf", "lgbm"]], xlabel="validation macro-F1",
       title="A single split can land anywhere in a wide range")
fig.legend(loc="outside lower center", ncols=2)
P.save(fig, "07_holdout_vs_cv")
flip = (single.rf >= single.lgbm).mean()
summary = pd.DataFrame({"single split min": single.min(), "single split max": single.max(),
                        "single split SD": single.std(), "CV mean": cvf["mean"], "CV standard error": cvf["std"] / np.sqrt(15)})
print(f"In {flip:.0%} of single splits Random Forest scored at least as high as LightGBM.")
summary.loc[["logreg", "rf", "lgbm"]]
# %% [markdown]
# **Before** cross-validation, the score of one model depends heavily on which 20 % of plates happened to be chosen:
# LightGBM alone ranged from about 0.78 to 0.87 across 30 single splits, and a lucky split for Logistic Regression
# (up to 0.78) beat an unlucky one for Random Forest (from 0.75). The ranking between LightGBM and Random Forest only
# flipped in 3 % of splits, so the conclusion was robust, but no single number could have been reported with
# confidence. **After** repeated cross-validation, the standard error of the mean is about 0.005 to 0.011, roughly
# five times smaller than the spread of one split, and paired tests on identical folds can separate the models.
#
# ### Learning curves: would more data help?
# %%
lc = read("07_learning_curves.csv")
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for ax, m in zip(axs, ["logreg", "rf", "lgbm"]):
    d = lc[lc.model == m]
    ax.plot(d.n_train, d.train_macro_f1, "o-", color=P.STEEL, lw=2, label="training plates")
    ax.fill_between(d.n_train, d.macro_f1 - d.macro_f1_sd, d.macro_f1 + d.macro_f1_sd, color=P.ACCENT, alpha=.15, lw=0)
    ax.plot(d.n_train, d.macro_f1, "o-", color=P.ACCENT, lw=2, label="validation plates")
    ax.set(title=names[m], xlabel="training plates used")
axs[0].set(ylabel="macro-F1", ylim=(0.3, 1.02))
axs[0].legend(loc="lower right")
P.save(fig, "07_learning_curves")
lc.pivot(index="fraction", columns="model", values="macro_f1").round(3)
# %% [markdown]
# Validation scores are still rising at the full training size for the trees: **more labelled plates would
# probably help**, especially for the rare faults. Logistic Regression flattens early with low training and
# validation scores (high bias). The trees have a large train-validation gap (high variance), which is why
# regularisation in notebook 05 mattered more for probabilities than for macro-F1.
#
# ## 3. More explainable AI
# ### Ablation: which groups of measurements does the model need?
# %%
ab = read("07_ablation.csv")
ab
# %%
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4), sharey=False)
w = ab[ab.config.str.startswith("without")].sort_values("diff")
a1.barh(w.config.str.replace("without ", ""), w["diff"], color=P.ACCENT, height=.55)
a1.axvline(0, color=P.MUTED, lw=1)
a1.set(title="Removing one group: change in macro-F1", xlabel="Δ macro-F1 against all 23 features")
o = ab[ab.config.str.startswith("only")].sort_values("macro_f1")
a2.barh(o.config.str.replace("only ", ""), o.macro_f1, color=P.STEEL, height=.55)
a2.axvline(ab.set_index("config").macro_f1["All 23 features"], color=P.ACCENT, ls="--", lw=1.5, label="all features")
a2.set(title="Using one group alone: macro-F1", xlabel="macro-F1", xlim=(0, 1))
a2.legend(loc="lower right")
P.save(fig, "07_ablation")
# %%
apc = read("07_ablation_per_class.csv").pivot(index="config", columns="fault", values="f1")[C.CLASSES]
rows = ["All 23 features"] + [f"without {g}" for g in GROUPS]
delta = apc.loc[rows[1:]] - apc.loc["All 23 features"]
fig, ax = plt.subplots(figsize=(7.5, 3.3))
lim = np.abs(delta.to_numpy()).max()
P.heatmap(ax, delta.to_numpy(), delta.index, [LABEL[c] for c in C.CLASSES], fmt="{:+.2f}", cmap=P.DIVERGING.reversed(),
          vmin=-lim, vmax=lim)
ax.set(title="Which fault loses most when a group is removed (Δ F1)")
P.save(fig, "07_ablation_per_class")
# %% [markdown]
# ### Permutation importance, single features and whole groups, against SHAP
# Permutation importance shuffles one input on the test plates and measures how much macro-F1 falls. It is
# model-agnostic and measures *reliance*, while SHAP measures *contribution*. Shuffling a whole group at once avoids
# the problem that correlated features cover for each other.
# %%
pm = read("07_permutation.csv")
pf = facts("07_permutation_facts.json")
print(f"Rank agreement between permutation importance and SHAP (Spearman): {pf['spearman_permutation_vs_shap']:.2f}")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
f = pm[pm.kind == "feature"].sort_values("mean_drop").tail(12)
a1.barh(f.name, f.mean_drop, xerr=f.sd_drop, color=P.STEEL, height=.6, error_kw={"lw": 1, "ecolor": P.MUTED})
a1.set(title="Top 12 single features", xlabel="drop in test macro-F1 when shuffled")
g = pm[pm.kind == "group"].sort_values("mean_drop")
a2.barh(g.name, g.mean_drop, xerr=g.sd_drop, color=P.ACCENT, height=.55, error_kw={"lw": 1, "ecolor": P.MUTED})
a2.set(title="Whole groups shuffled together", xlabel="drop in test macro-F1")
P.save(fig, "07_permutation")
# %% [markdown]
# The two methods agree on the ranking (Spearman ≈ 0.8). Shuffled one at a time, many size and luminosity
# features look unimportant because a correlated twin replaces them; shuffled **as a group**, size and luminosity
# clearly matter. The production setting is the single most relied-upon group, which confirms the shortcut risk
# documented in notebook 06 and the scope guard in the app.
#
# ### A surrogate decision tree: the model in readable rules
# A shallow tree is trained to copy the deployed model's answers. **Fidelity** is how often the tree agrees with
# the model on plates it has not seen.
# %%
sg = read("07_surrogate.csv")
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(sg.depth, sg.fidelity_test, "o-", color=P.ACCENT, lw=2, label="agrees with the model (test plates)")
ax.plot(sg.depth, sg.accuracy_test, "o-", color=P.STEEL, lw=2, label="correct (test plates)")
ax.axvline(6, color=P.MUTED, ls="--", lw=1)
ax.set(xlabel="tree depth", ylabel="share of plates", ylim=(0.4, 0.9),
       title="A readable tree copies the model only partly")
ax.legend(loc="lower right")
P.save(fig, "07_surrogate")
print((C.EXPERIMENTS / "07_surrogate_rules.txt").read_text()[:2500])
# %% [markdown]
# A depth-6 tree (23 leaves) agrees with the deployed model on about three quarters of test plates. Its first
# splits are physically meaningful (defect width `Log_X_Index`, area, position and steel type), but the remaining
# quarter of decisions needs interactions that a small tree cannot express. This is evidence that the boosted model
# is doing more than a few simple thresholds, and a warning that the rules are a **summary**, not the model.
#
# ### Why are some faults easy? A map of the SHAP explanations
# Each test plate is placed by its full SHAP explanation (23 features × 7 faults) using t-SNE. Plates that the
# model explains in the same way land close together.
# %%
with np.load(C.EXPERIMENTS / "06_shap_values.npz", allow_pickle=True) as z:
    sv, rows = z["test_shap"], z["test_row_id"]
pred = read("06_test_predictions.csv").query("model == 'lgbm'").set_index("row_id").loc[rows]
pred = pred.rename(columns={"y_true": "true", "y_pred": "lgbm_pred"})
emb = TSNE(2, perplexity=30, random_state=C.SEED, init="pca").fit_transform(sv.reshape(len(sv), -1))
fig, ax = plt.subplots(figsize=(7.5, 5.4))
for c in C.CLASSES:
    k = (pred.true == c).to_numpy()
    ax.scatter(emb[k, 0], emb[k, 1], s=18, color=P.CLASS_COLORS[c], label=LABEL[c], edgecolor="white", lw=.4)
wrong = (pred.true != pred.lgbm_pred).to_numpy()
ax.scatter(emb[wrong, 0], emb[wrong, 1], s=42, facecolor="none", edgecolor=P.INK, lw=1, label="misclassified")
ax.set(xticks=[], yticks=[], title="Easy faults form their own islands; hard ones share one region")
ax.grid(False)
ax.legend(fontsize=8, ncols=2, loc="best")
P.save(fig, "07_shap_map")
# %% [markdown]
# Z-scratch, K-scratch and Stains form **separate, clean islands**: the model explains them with their own,
# consistent evidence (long X-extent and thickness for K-scratch; small, bright areas for Stains; edge and
# orientation for Z-scratch). Bumps, Other faults and Pastry share a single region, and almost all misclassified
# plates (circled) sit in it. That is *why* the model is good where it is good: those faults have a distinct
# measurement signature, while the other three do not.
#
# ## 4. Where the model is good, and where it is not
# Accuracy by segment, with 95 % Wilson intervals. Cross-validation uses the 1,552 training plates (three
# repeats pooled); the test set is shown for confirmation.
# %%
sl = read("07_slices.csv")
sl["source"] = np.where(sl.source.str.startswith("cross"), "cross-validation", "test")
segs = ["Model confidence", "Setting frequency", "Defect size (area)", "Plate thickness", "Position across strip",
        "Steel type", "Conveyor length", "Mean brightness"]
cv_rows = sl[sl.source == "cross-validation"].set_index(["segment", "value"])
overall = float((cls[oof[PCOLS].to_numpy().argmax(1)] == oof.y_true.to_numpy()).mean())  # pooled OOF accuracy, final LightGBM
fig, axs = plt.subplots(2, 4, figsize=(13, 6.4), sharex=True)
for ax, seg in zip(axs.ravel(), segs):
    d = sl[sl.segment == seg]
    vals = list(dict.fromkeys(d[d.source == "cross-validation"].sort_values("accuracy").value))
    for off, src, col, mk in ((-.15, "cross-validation", P.STEEL, "o"), (.15, "test", P.ACCENT, "D")):
        e = d[d.source == src].set_index("value").reindex(vals)
        yy_ = np.arange(len(vals)) + off
        ax.errorbar(e.accuracy, yy_, xerr=[e.accuracy - e.acc_low, e.acc_high - e.accuracy], fmt=mk, color=col,
                    capsize=2, ms=5, label=src)
    ax.axvline(overall, color=P.MUTED, ls="--", lw=1)
    ax.set_yticks(range(len(vals)), [f"{v} (n={int(cv_rows.loc[(seg, v), 'n'])})" for v in vals], fontsize=8)
    ax.set_title(seg, fontsize=10)
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
for ax in axs[1]:
    ax.set_xlabel("accuracy")
fig.suptitle("Where the model is strong and weak (dashed line: overall accuracy)", x=0.01, ha="left", fontweight="bold")
P.save(fig, "07_slices")
# %%
rec = read("07_slices_class_recall.csv")
r2 = rec[rec.segment == "Plate thickness"].pivot(index="value", columns="fault", values="recall")
r2 = r2.reindex(index=["≤40", "41-60", "61-80", "81-100", "101-150", ">150"], columns=C.CLASSES)
fig, ax = plt.subplots(figsize=(7.5, 3.4))
m = np.ma.masked_invalid(r2.to_numpy())
P.heatmap(ax, m.filled(np.nan), r2.index, [LABEL[c] for c in C.CLASSES], fmt=None, vmax=1)
for i in range(r2.shape[0]):
    for j in range(r2.shape[1]):
        v = r2.iat[i, j]
        ax.text(j, i, "–" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="white" if (not np.isnan(v) and v > .6) else P.INK)
ax.set(title="Recall by fault and plate thickness (cross-validation; '–' = fewer than 5 plates)", ylabel="thickness")
P.save(fig, "07_slices_class_recall")
read("07_confusions.csv").head(8)
# %% [markdown]
# **Strong:** the largest 25 % of defects (accuracy ≈ 0.96), defects near the strip's left edge (≈ 0.90),
# plates from frequent production settings (≈ 0.87), thin plates (≤ 40, ≈ 0.86), and any prediction made with
# ≥ 90 % confidence (≈ 0.99, on 39 % of plates).
#
# **Weak:** plates 81–150 thick (0.66–0.69), rare or unseen production settings (0.58–0.68), A300 steel (0.75),
# small defects (≈ 0.73), and predictions with 40–60 % confidence (≈ 0.52). The test set shows the same pattern,
# with wider intervals. Most weak segments are where Other faults and Bumps dominate, so the slices and the
# confusion matrix tell one consistent story. These segments are shown in the app's *Strengths & weaknesses* page.
