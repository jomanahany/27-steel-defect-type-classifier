# 04 · Baseline Models

**Project 27: Steel Defect Type Classifier** (Phase 4)

This notebook compares default-hyperparameter baselines, as fixed in `docs/METHODOLOGY.md`:

- Models: Logistic Regression, Random Forest and LightGBM.
- Feature sets: `full` (27), `reduced` (23) and `reduced_eng` (25).
- Class weighting: none vs `balanced`.
- References: `DummyClassifier` (stratified and most-frequent), plus the setting-lookup probe as a *diagnostic* reference.

Every configuration is evaluated on the **same 15 stratified splits** (5 folds × 3 repeats, seed 42) on the training set only.

There is **no hyperparameter tuning, no SMOTE and no test-set use** in this phase.
