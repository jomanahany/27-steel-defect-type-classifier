# Methodology and Experimental Design: Project 27

_Phase 3, 2026-12-11. The evidence is in `notebooks/02_*` (EDA) and `notebooks/03_Preprocessing_and_Validation_Design.ipynb`. No classifier has been trained._

## 1. Task and success criteria
- **Task:** single-label, 7-class classification of a detected surface defect from 27 inspection measurements.
- **Primary metric:** macro-F1, which weights the rare classes Stains (3.7 %) and Dirtiness (2.8 %) equally with the large ones.
- **Secondary metrics:** accuracy, macro precision, macro recall, weighted-F1, per-class P/R/F1, confusion matrix, and macro OvR ROC-AUC (suitable here because all models output scores).
- **Reliability:** multiclass Brier score, log loss, top-label ECE and reliability diagrams.

**Measurable success criteria (fixed before training):**
1. CV macro-F1 is clearly above two references: a `DummyClassifier(strategy="stratified")`, and the **setting-lookup probe (0.67)**, which only recognises the production setting. A model that cannot beat 0.67 adds little beyond plant context.
2. No class has CV F1 below 0.50, so no defect type is effectively ignored.
3. The grouped-CV result is reported next to it, so the drop on unseen settings is known rather than hidden.
4. The selected model's scores are shown as probabilities only if calibration is acceptable (§7); otherwise the app labels them "scores".

## 2. Data handling
| Step | Decision | Evidence |
|---|---|---|
| Cleaning | None needed: 0 missing, 0 duplicates, 0 rule violations | NB01 |
| Outliers | All kept; they are valid and define K_Scatch | NB02 F4 |
| Split | Approved stratified 80/20 (seed 42), saved indices; test used once in Phase 6 | NB01 §7 |
| Test scope | 93.8 % of test rows share a production setting with train, so the test estimates **known-setting** performance | NB03 §4 |

## 3. Features
| Set | n | Content | Role |
|---|---|---|---|
| `full` | 27 | all published features | comparison only |
| `reduced` | 23 | without the 4 exact copies (A400, LogOfAreas, X_Maximum, Y_Maximum) | **default** |
| `reduced_eng` | 25 | reduced + `Mean_Luminosity`, `Luminosity_Range` | candidate |

The removal is justified analytically: each copy is an exact function of kept features (error ≤ 5.5e-5), so no information is lost (NB03 §1). The requirements also ask for a with/without comparison, so Phase 4 tests it empirically. The engineered features are stateless row formulas.

## 4. Preprocessing (fitted inside each training fold only)
| Model | Steps | Why |
|---|---|---|
| Logistic Regression | log10 on 8 heavy-tailed positive features → StandardScaler on all continuous; steel-type flag passed through | Skew 2.2–5.3 → ≤ 1.0; scaling is needed for the penalised solver; log is stateless and readable |
| Random Forest, LightGBM | none (column selection only) | Trees are invariant to monotone transforms; keeping raw units makes SHAP values readable in physical units |

There are no categorical encoders and no imputers (no missing values). The app still validates inputs (§9). Implementation: `src/steel_defects/features.py` and `models.py`, one `Pipeline(prep → clf)` per model.

## 5. Models
| Model | Family | Why it is here | Defaults (Phase 4) |
|---|---|---|---|
| Logistic Regression (multinomial, L2) | linear | interpretable reference; tests whether classes are linearly separable after log/scale | sklearn defaults (C=1, lbfgs), `max_iter=5000` for convergence only |
| Random Forest | bagged trees | robust to skew, outliers and collinearity; low tuning sensitivity | sklearn defaults (100 trees) |
| LightGBM | gradient-boosted trees | usually strongest on tabular data; handles interactions | library defaults |

`random_state=42` is set everywhere. A `DummyClassifier` (stratified) is the floor.

## 6. Class imbalance
1. **Class weights first.** Phase 4 runs every model both with `class_weight=None` and `"balanced"`, on identical folds. The better setting per model is chosen by CV macro-F1.
2. **SMOTE only if justified.** In Phase 5 it is tried for the selected model(s) only if Stains or Dirtiness CV F1 stays below 0.70 with weights. It runs through `imblearn.pipeline.Pipeline`, so oversampling happens inside the training fold after preprocessing and validation rows are never resampled. It is adopted only if mean macro-F1 improves by more than one standard error of the paired fold differences.
3. **No under-sampling.** Only 1,552 training rows are available.

## 7. Validation design
| Scheme | Use | Setup |
|---|---|---|
| **Primary**: `RepeatedStratifiedKFold(5 × 3)` | baselines, feature-set and weight comparison, selection | same 15 splits for every model (paired comparison); report mean ± SD of macro-F1 and pooled out-of-fold per-class metrics |
| Tuning | Phase 5 hyperparameter search | `RandomizedSearchCV` on `StratifiedKFold(5)` (seed 42), scoring `f1_macro`, about 40–60 candidates per model; tuned configs are then re-scored on the primary scheme with a **different seed** (2026) to reduce selection optimism |
| **Secondary**: `StratifiedGroupKFold(5)` × 3 shuffles, groups = production setting | robustness on unseen settings; tie-breaker | macro-F1 on **pooled OOF predictions per repeat**, because some grouped folds contain 0 Stains |
| Test (once) | Phase 6 final estimate | refit the selected pipeline on all 1,552 training rows, then predict the 389 test rows once |

Why grouped: there is no plate or batch ID. The production setting (conveyor × thickness × steel type) is the best available proxy, and it alone reaches macro-F1 0.67 under random folds versus 0.07 under grouped folds (NB03 §4). Random CV is therefore optimistic when settings recur, and grouped CV is pessimistic; together they bracket the realistic performance.

**Leakage controls:**
- Every learned step is inside the Pipeline.
- The split indices are fixed.
- EDA and design used training rows only.
- No feature selection or resampling happens outside folds.
- The test set is not used for any choice.

## 8. Model selection rule (fixed in advance)
1. Pick the highest primary-CV macro-F1 (mean of 15 folds).
2. If the top candidates are within one standard error of the paired fold differences, prefer, in this order:
   - the smaller drop under grouped CV;
   - better calibration (lower log loss);
   - the simpler model.
3. Check the success criteria in §1. Accuracy is never used alone.

## 9. Calibration, thresholds, explainability, app
- **Calibration (Phase 5/6):** reliability diagrams, Brier score, log loss and ECE come from out-of-fold probabilities. Try `CalibratedClassifierCV` (sigmoid and isotonic, internal 5-fold on training data) and keep it only if CV log loss improves without lowering macro-F1.
- **Decision thresholds:** these are not optimised by default. With 44–58 rare-class training rows, per-class threshold search would overfit. It would be considered only if CV shows a systematic recall/precision imbalance for a class, and then tuned on OOF predictions only.
- **SHAP (Phase 6):** `TreeExplainer` for RF/LightGBM on untransformed features (physical units), or `LinearExplainer` on scaled features for LR. It provides:
  - global mean |SHAP| across all classes;
  - per-class beeswarm plots that compare the drivers of each defect type;
  - local waterfall plots for correct and misclassified test cases.

  Correlated blocks (size, X-extent, luminosity) are interpreted as blocks, and reliance on setting features is reported explicitly. Permutation importance is computed on validation data as a cross-check.
- **App (Phase 7):** it loads the single saved pipeline (`joblib`). Inputs are validated against the 23–25 feature schema and the observed training ranges (with a warning when out of range). It shows the prediction, the class scores and a local SHAP explanation, and it states its limitations (one plant, known settings).

## 10. Phase 4–6 experiment plan
| ID | Experiment | Configs | Fits |
|---|---|---|---|
| E3 | Reference floors: Dummy + setting-lookup probe | 2 | 30 |
| E4 | Baselines: 3 models × {full, reduced, reduced_eng} × {None, balanced}, defaults | 18 | 270 |
| E5 | Grouped CV for the best config per model | 3 | 45 |
| E6 | Tuning (Phase 5) on the best feature set/weight per model, plus a re-score with seed 2026 | 3 searches | ≈ 3 × 50 × 5 |
| E7 | SMOTE (conditional, §6) and calibration (§9) | ≤ 4 | ≤ 60 |
| E8 | Final: refit on train, test once, then error analysis, calibration and SHAP | 1 | 1 |

New dependencies, installed into `.venv` only when needed: `lightgbm 4.7.0` (installed in Phase 3), `shap`, `streamlit` and `imbalanced-learn` (wheels for Python 3.14 confirmed by a pip dry run).

## 11. Amendments after Phase 4 (evidence in `notebooks/04_Baseline_Models.ipynb`)
- **Feature set:** `reduced` (23) for all models; no feature-set difference was significant (D24).
- **Weighting:** LR stays unweighted (balanced weighting significantly hurt it); RF and LightGBM use `balanced` (D25).
- **SMOTE:** dropped. The §6 trigger was not met (Stains F1 0.95, Dirtiness 0.84) (D27).
- **Tuning candidates:** LightGBM and RF; LR tunes C only (D26). Main targets are regularisation and the Pastry/Bumps/Other_Faults confusion (D28).
- **Noise:** differences < ~0.01 macro-F1 are treated as noise (D29).

## 12. Amendments after Phase 5 (evidence in `notebooks/05_Model_Optimization.ipynb`)
- **Tuning protocol.** Hyperparameters are tuned on StratifiedKFold(5, seed 42). Every candidate is then re-scored on fresh RepeatedStratifiedKFold(5×3, seed 2026) splits, paired with the default baselines.
- **Selection rule.** The one-SE rule picks the lowest-capacity configuration within one SE of the best (D30, D31).
- **Calibration.** Temperature scaling (`CalibratedClassifierCV`, inner 5-fold CV) is part of the final pipeline, fitted only on training data (D33).
- **Rejected calibrators.** Isotonic and sigmoid were rejected on log-loss evidence.
- **Recommended final model.** Tuned LightGBM with temperature scaling (D35), pending approval.
- **Logistic Regression** (alpha = 1, L1) remains as the interpretable reference.
- **App feature.** The Phase 7 app will show calibrated probabilities and can flag low-confidence predictions for manual inspection (D34). The threshold is a user setting; it is not tuned on the test set.

## 13. Deployment (Phase 7)
- The app loads the saved, calibrated pipeline and never retrains. It uses the same 27-column input schema; feature selection happens inside the pipeline.
- Inputs are validated before prediction. Invalid rows are rejected one at a time; suspicious values produce warnings (D40).
- A plate is sent to an inspector when its confidence is below a user-set threshold (default 0.60) or when its production setting did not appear in training (D41).
- Explanations use the same SHAP method as Phase 6 (D37).
