# 06 · Final Evaluation and Explainability

**Project 27: Steel Defect Type Classifier** (Phase 6)

This notebook evaluates the model selected in Phase 5 on the held-out test set and then explains it with SHAP.

**Final model:** tuned LightGBM with temperature scaling. It uses 23 features and `class_weight="balanced"`, and is wrapped in `CalibratedClassifierCV(method="temperature", cv=5)`.

**Order of operations** (all done by `scripts/run_phase6.py`):

1. **Evaluation plan written first.** The plan was saved to `reports/experiments/06_evaluation_plan.json` *before* any test row was read. It fixes the metrics, the bootstrap, the CV-consistency check and the SHAP method.
2. **Fit on training data.** The final model and two reference models (Random Forest and Logistic Regression, both tuned and calibrated the same way) were fitted on all 1,552 training rows and saved to `models/`.
3. **Single test prediction.** The 389 test rows were predicted **once** and the predictions cached. The script refuses a second run.
4. **Report only.** Everything below is analysis of those cached predictions. Nothing seen here is used to change or choose a model.
   - The two reference models are shown for context only.
   - The confidence thresholds are descriptive only.
