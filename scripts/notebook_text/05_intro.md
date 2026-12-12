# 05 · Model Optimization and Calibration

**Project 27: Steel Defect Type Classifier** (Phase 5)

This phase optimises the configuration approved after Phase 4:

- Feature set: `reduced` (23 features).
- Class weights: `balanced` for the tree models (Random Forest also tries `balanced_subsample`), none for Logistic Regression.
- No SMOTE.

The goal is the most **reliable** model, not the highest number. The phase answers five questions:

1. **Tuning.** Does tuning help at all once the optimism of selection is removed? Small search spaces, centred on regularisation, are searched on seed-42 folds; every candidate is then re-scored on fresh seed-2026 folds, paired with the default baselines.
2. **Simplicity.** Is a simpler model as good? The **one-standard-error rule** prefers the lowest-capacity configuration whose score is within one SE of the best. Complexity curves show where extra capacity stops paying off.
3. **Calibration.** Can the probabilities be trusted? Four options are compared (none, sigmoid, isotonic, temperature), each fitted inside the training folds only, using log loss, multiclass Brier score, ECE and reliability diagrams.
4. **Robustness.** Do the gains survive grouped CV by production setting?
5. **Errors.** Where do the remaining errors come from (Pastry, Bumps, Other_Faults), and can they be reduced with a justified change?

The compute runs in `scripts/run_phase5.py`, which caches its results in `reports/experiments/05_*`; this notebook analyses those cached results.

All decision rules (one-SE simplicity, the calibration choice, and the significance threshold of a corrected paired t-test at p < 0.05) were written into `05_run_config.json` **before** the re-scoring, calibration and grouped stages ran.

**The test set is not touched.**
