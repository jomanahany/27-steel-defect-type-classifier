# Project 27: Final Independent Audit

_Audit date: 2026-12-11, 19:45–20:15 local time. Environment: project `.venv` (Python 3.14.4, scikit-learn 1.10.0, LightGBM 4.7.0, shap 0.54.1, streamlit 1.68.0)._

**Approach.** Every claim below was re-checked against the files on disk by re-running code. Earlier reports were not trusted.
- Where possible, metrics were recomputed with plain scikit-learn rather than the project's own `evaluation.py`.
- The audit scripts live outside the project, in the session scratch folder: `audit_notebooks.py`, `audit_checks.py`, `audit_checks2.py` and `audit_refit.py`.
- No result, model or document was changed, apart from creating this file. Section 12 lists every file the re-execution rewrote.

## Verdict

| # | Check | Result |
|---|---|---|
| 1 | Mandatory university requirements | **Pass, with one partial:** the "short demo" exists only as a written script; no video was recorded. See §1. |
| 2 | Three models implemented and fairly compared | **Pass** |
| 3 | Final model selection supported by validation results | **Pass** |
| 4 | Test set untouched until the final evaluation | **Pass**, with two minor, disclosed caveats (§4) |
| 5 | No data leakage | **Pass** for preprocessing, tuning and calibration. Residual risk from near-duplicate plates in the same production setting is measured and documented, not eliminated (§5). |
| 6 | Reported metrics come from actual execution | **Pass**. The metrics were recomputed independently and the final model was refitted and cross-validated again from scratch (§6). |
| 7 | SHAP global, local and multiclass explanations work | **Pass** (§7) |
| 8 | Streamlit app loads the exact final trained pipeline | **Pass** (§8) |
| 9 | All 34 tests pass in the current environment | **Pass**: 34 passed in 47.9 s (§9) |
| 10 | All notebooks execute from a clean state | **Pass**: 6/6 ran in fresh kernels with outputs cleared, 0 errors. All 97 figure and table files they regenerate were byte-identical (§10). |
| – | Final report accurately reflects the experiments | **Pass**. 40+ numbers were checked and none were wrong. Three wording or precision issues are listed in §11. |

## Requested facts

### Final model
**Tuned LightGBM, wrapped in temperature scaling.**
- **Pipeline:** `CalibratedClassifierCV(method="temperature", cv=StratifiedKFold(5, seed 42), ensemble=True)` around `Pipeline → LGBMClassifier`. It contains 5 calibrated sub-models.
- **Hyperparameters:** `num_leaves=16, max_depth=8, n_estimators=200, learning_rate=0.03, min_child_samples=5, colsample_bytree=0.5, subsample=1.0, reg_lambda=0, class_weight="balanced"`.
- **Features:** 23 of the 27 inputs. The 4 structural copies are dropped inside the pipeline.

### Scores

| | Value | How it was checked |
|---|---|---|
| **Validation macro-F1** (RepeatedStratifiedKFold 5×3, seed 2026, training rows only) | **0.826 ± 0.020** (0.8258 ± 0.0205) | Re-run independently in this audit with my own fold loop: **0.8258 ± 0.0205** and log loss 0.5151, identical to `05_calibration_folds.csv` |
| Grouped CV macro-F1 (unseen production settings) | 0.773 | `05_grouped_vs_stratified.csv` |
| **Test macro-F1** (389 rows, used once) | **0.807**, 95 % bootstrap CI [0.755, 0.848] | Recomputed from the cached predictions with `sklearn.metrics`: 0.8070. CI re-derived from `06_bootstrap.csv.gz` |
| **Test accuracy** | **0.781** (304 of 389) | Recomputed: 0.7815 |
| Test log loss / ROC-AUC (OvR macro) / ECE | 0.531 / 0.966 / 0.038 | Log loss recomputed: 0.5305 |

The references on the same test rows:
- Random Forest: macro-F1 0.804, accuracy 0.774.
- Logistic Regression: macro-F1 0.748, accuracy 0.730.

### Most difficult defect classes (test set, recomputed)

| Class | Precision | Recall | F1 | Test rows |
|---|---|---|---|---|
| **Pastry** | 0.564 | 0.688 | **0.620** | 32 |
| **Bumps** | 0.699 | 0.716 | **0.707** | 81 |
| **Other_Faults** | 0.724 | 0.719 | **0.721** | 135 |
| Stains | 0.857 | 0.857 | 0.857 | 14 |
| Dirtiness | 0.900 | 0.818 | 0.857 | 11 |
| K_Scatch | 0.973 | 0.910 | 0.940 | 78 |
| Z_Scratch | 0.972 | 0.921 | 0.946 | 38 |

**Main confusions (true → predicted):**
- Other_Faults → Bumps: 22
- Bumps → Other_Faults: 18
- Other_Faults → Pastry: 12
- Pastry → Other_Faults: 8

**Errors cluster in three classes.** In cross-validation, 82 % of errors fall within Pastry, Bumps and Other_Faults (`05_errors` text and the cached out-of-fold predictions).

### Most important SHAP findings (recomputed from `06_shap_values.npz`)
1. **The top global drivers are:**
   - Steel_Plate_Thickness
   - Length_of_Conveyer
   - X_Minimum
   - TypeOfSteel_A300
   - Minimum_of_Luminosity
   - Orientation_Index
   - Edges_Y_Index
   - Square_Index
2. **Production-setting variables carry a disproportionate share.**
   - Conveyor length, thickness and steel type are 3 of 23 inputs (13 %) but carry **27.1 %** of the mean |SHAP|.
   - That share is **54 % for Z_Scratch** and 32 % for K_Scatch.
   - This is the model's main shortcut risk. It matches the accuracy drop on the 24 test plates from settings never seen in training: 0.583, against 0.795 on known settings.
3. **Class-specific drivers are physically plausible:**

   | Class | Top drivers | Plain meaning |
   |---|---|---|
   | Pastry | Edges_Y_Index, Orientation_Index | edge shape and orientation |
   | Stains | Pixels_Areas, Sum_of_Luminosity | small, bright regions |
   | Dirtiness | Square_Index, Y_Minimum, X_Minimum | shape and position |
   | K_Scatch | Steel_Plate_Thickness, Outside_X_Index, Log_X_Index | thickness and X-extent |
4. **The explanations are stable.** Global ranking on training rows vs test rows: Spearman ρ = **0.995**.
5. **Agreement with Logistic Regression coefficients is partial.**
   - Clear agreement: Pastry (ρ 0.69), Dirtiness (0.55), Z_Scratch (0.44).
   - None or negative: K_Scatch 0.04, Other_Faults 0.02, Stains 0.21, Bumps −0.34.

### Locations

| Item | Path |
|---|---|
| Final report | `reports/final_report/FINAL_REPORT.md` |
| Trained final model | `models/lgbm_temperature.joblib` (sha256 `d983f8ff…3c4da02`, matches `models/model_card.json`) |
| Reference models | `models/rf_temperature.joblib`, `models/logreg_temperature.joblib` |
| Notebooks | `notebooks/01_…` to `notebooks/06_Final_Evaluation_and_Explainability.ipynb` |
| Streamlit app | `app/streamlit_app.py`; inference and validation in `src/steel_defects/inference.py` |
| Tests | `tests/test_app.py`, `tests/test_evaluation.py` |
| This audit | `FINAL_AUDIT.md` |

---

## Detailed findings

### 1. University requirements (`docs/university/ML_Project_Requirements_Final.pdf`, 5 pages, re-read for this audit)
- **01 Problem definition, 02 Cleaning, 03 EDA:** all mandatory items have evidence in NB01 and NB02 and in `reports/data_quality_report.md`. Spot checks:
  - 20 validity rules with 0 violations (`01_validity_checks.csv`).
  - 0 duplicate feature rows.
  - 32 feature pairs with |ρ| ≥ 0.8 (`02_high_corr_pairs.csv`).
  - VIF comparison present.
  - The optional automated EDA report was not done; it is optional.
- **04 Preprocessing:**
  - X and y are defined, with a stratified split.
  - All transforms sit inside sklearn Pipelines.
  - Feature sets with and without engineered features were compared with paired tests (`04_paired_tests.csv`; all |Δ| ≤ 0.007, all p > 0.24).
  - Imbalance was handled only through class weights inside the folds. SMOTE was not needed.
- **05 Build and train:**
  - Three meaningfully different algorithms: a linear model, a bagged-tree ensemble and a boosted-tree ensemble.
  - Identical folds and feature definitions; defaults were trained before tuning.
  - Runtime and complexity were recorded (`fit_seconds`, `complexity` in `04_cv_summary.csv`).
  - Tuning used training rows only; default and tuned results are compared in `05_tuning_paired_tests.csv`.
- **06 Evaluation:**
  - Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, error analysis and reliability (calibration curves, Brier, ECE) are all present.
  - Selection was by validation, and the test set was used once.
- **07 XAI:** SHAP global, per-class and local explanations, plain-language text, a domain comparison, and bias/limitations notes.
- **08 App:**
  - The saved full pipeline is reloaded.
  - Inputs are validated for fields, types, ranges, missing values and impossible categories, with friendly errors.
  - The same schema is used, with prediction plus SHAP.
  - Probabilities are shown, justified by calibration.
  - Local launch instructions exist (README, `docs/DEPLOYMENT.md`).
- **Final submission:** code, provenance, dependencies and written workflow are complete.
  - **Partial:** "short demo". `docs/DEMO.md` is a walkthrough script and **no demo video was recorded**. If the course expects a video, this item is open.
  - The app is not deployed online. The requirement accepts "deployment link **or** launch guide", and a launch guide exists.

### 2. Three models, fair comparison
- **Same splits, same preprocessing and scoring:**
  - All models were scored on the same RepeatedStratifiedKFold splits (5×3, seed 42 in Phase 4; fresh seed 2026 for re-scoring and calibration).
  - The feature-set definitions and the scoring code are identical.
  - Both dummy baselines are included (stratified: 0.136).
- **Equal treatment of weighting and tuning:**
  - Class weighting was tested for every model; balanced weighting was kept only where it helped (trees yes, Logistic Regression no: −0.055, p = 0.013).
  - Each model received a tuning search: LightGBM 60, Random Forest 40, Logistic Regression 33 candidates. Candidates were then re-scored on fresh folds and paired with the defaults.
  - All three received the same four calibration options.
- **Significance testing:** comparisons use the Nadeau–Bengio corrected paired t-test.

### 3. Final model selection
Validation (seed-2026 folds, `05_final_candidates.csv`):

| Model | Macro-F1 | Log loss | Grouped CV |
|---|---|---|---|
| LightGBM | **0.826** | **0.515** | **0.773** |
| Random Forest | 0.793 | 0.588 | 0.744 |
| Logistic Regression | 0.722 | 0.757 | 0.658 |

- **LightGBM vs Random Forest:** +0.033 macro-F1 and −0.073 log loss, both p < 0.001.
- **The selection file predates the test predictions.** `05_selected.json` was written at 16:41. The test predictions were written at 17:16.
- **The documentation states the limits honestly:**
  - Tuning did *not* significantly improve LightGBM's macro-F1 (+0.007, p = 0.45). The documents say so rather than claiming a gain.
  - The gain was in log loss (−0.178, p < 0.001).
  - On the test set alone, LightGBM and Random Forest are tied on macro-F1 (+0.003, CI [−0.029, 0.032]). The selection rests on validation, as required.

### 4. Test-set isolation
- **Split integrity:**
  - 1,552 / 389, disjoint and complete. Class shares differ by at most 0.14 percentage points.
  - `split_indices.csv` was last written at 15:38, before any model was trained.
  - No test row is an exact feature-duplicate of a training row.
- **Code paths:** every script and notebook that calls `train_test_frames` discards the test frame, except:
  - `run_phase6.py stage_test`, which predicts once and refuses to run again once `06_test_predictions.csv` exists;
  - NB06, which reads the test *feature values* only to colour a SHAP beeswarm plot;
  - the app's example batch (features only, no labels);
  - one consistency test that checks 40 cached rows.
  - `inference.build_reference_files()` (known settings and feature ranges) uses training rows only.
- **File order:** split (15:38) → Phase 4 CV (16:24) → tuning and selection (16:36–16:41) → calibration and grouped CV (16:46) → evaluation plan (17:15:50) → model fit (17:15–17:16) → test predictions (17:16:14).
  - Timestamps show the order of writing. They cannot prove that nobody looked at the test rows. The code paths above are the stronger evidence.
- **Caveat 1, before the split:** NB01 ran its data-quality checks, class counts and the production-setting purity table on **all 1,941 rows before splitting**. This is descriptive only (nothing was fitted or tuned), and it is common practice. It means the test rows were not *literally* unseen in the descriptive sense.
- **Caveat 2, after the single test run:** some analyses were added and are clearly labelled descriptive. These are:
  - the selective-prediction table on test;
  - the unseen-setting subgroup (n = 24);
  - the SHAP setting share.

  The app's 0.60 review threshold comes from Phase 5 out-of-fold CV on training rows, not from test (`05_selective_prediction.csv`, D34/D41). The unseen-setting routing rule (D41) is a deployment safeguard and changes no model. It is motivated by grouped CV, a −0.05 drop measured on training rows, as well as by the test anecdote.
- **Audit's own use of the test rows:** to verify claim 8, this audit predicted all 389 test rows once more with the saved model. It only compared the output with the cached predictions, and nothing was chosen or changed.

### 5. Data leakage
- **Preprocessing:**
  - Scaling, log transform and feature selection sit inside Pipelines fitted per fold.
  - `test_scaler_learns_only_from_training_fold` passes, and NB03 §5 checks this as well.
- **Calibration:** the calibrators are fitted by an inner 5-fold CV inside each outer training fold (`run_phase5.stage_calibrate`).
- **Tuning:** the search ran on the training rows. Selection was confirmed on fresh folds.
- **No target-derived features:** the 4 dropped features are structural copies of inputs, not of the label.
- **Residual risk (documented, not leakage in the usual sense):** there is no plate or batch ID.
  - A lookup of each production setting's majority class scores 0.67 under random folds but 0.074 when whole settings are held out (`03_leakage_probe.csv`, confirmed).
  - Under grouped CV the final model scores 0.773 instead of 0.826, so random-fold estimates are probably optimistic for new settings.
  - 93.8 % of test plates come from settings that also appear in training, so the test score describes performance on **known** settings. This is stated in the report, the app and the limitations.

### 6. Metrics come from actual execution
Recomputed in this audit:
- **Test metrics** were recomputed with `sklearn.metrics` from `06_test_predictions.csv` (3 models × 389 rows). They match `06_test_metrics.csv` to 4 decimals.
  - The true labels match the raw UCI file.
  - The predicted label equals the argmax of the probabilities, and the probabilities sum to 1.
- **The saved model reproduces the cached test probabilities exactly.** Applied to all 389 test rows, `models/lgbm_temperature.joblib` gives a maximum absolute difference of **0.0**.
- **The model is reproducible from its recipe.** Refitting `run_phase6.calibrated("lgbm")` from scratch on the 1,552 training rows gives a model whose probabilities on the training rows are identical to the saved model's (maximum difference 0.0).
- **The validation result is reproducible.** An independent re-run of the final configuration's 15-fold CV gives macro-F1 **0.8258 ± 0.0205** and log loss 0.5151, exactly the recorded values.
- **Bootstrap CIs** were re-derived from `06_bootstrap.csv.gz` and match.
- **Confusion matrix, per-class F1, the unseen-setting subgroup (24 rows, 0.583) and selective prediction (coverage 0.792, accuracy 0.870 at 0.6)** were all recomputed and match.
- **Not re-executed:** the full tuning searches (133 candidates, about 10 minutes) and the Phase 4 grid (315 fits). Their cached outputs were checked for consistency and their key results were re-derived above, but the searches themselves were not repeated.

### 7. SHAP
- **Exact for each sub-model.** For each LightGBM sub-model, base value + Σ SHAP equals the model's raw margin to within **1e-14**. Checked on 2 sub-models × 20 rows × 7 classes.
- **Multiclass.** Values are stored as rows × 23 features × 7 classes, for both test (389) and training (1,552) rows.
- **Faithful to the calibrated model.** The aggregated explanation picks the same class as the calibrated model for 99.5 % of test rows, with a mean absolute probability difference of 0.003. **The maximum difference is 0.164 on a single row.** This occurs because the calibrated ensemble averages probabilities, while SHAP averages scaled logits. The report gives the 99.5 % and mean figures but not the maximum (§11).
- **Local explanations.** `inference.explain()` returns rows × 23 contributions for any chosen class and is deterministic (checked for Pastry and Bumps). The app's single-plate and batch pages render them (AppTest passes). NB06 contains local case studies (`06_shap_local.png`, `06_shap_local_cases.csv`).

### 8. The app uses the exact final pipeline
- **Same file.** `inference.load_artifacts()` does `joblib.load("models/lgbm_temperature.joblib")`. Its sha256 equals the one recorded in `model_card.json`.
- **Same model.**
  - The loaded object is `CalibratedClassifierCV(method="temperature")` with 5 sub-models and the selected hyperparameters.
  - It reproduces the reported test probabilities exactly (§6).
  - `app/streamlit_app.py` contains no `.fit(` call.
- **Same schema.** The app accepts the same 27-column schema as the trained pipeline; the selection of 23 features happens inside the pipeline.

### 9. Tests
`python -m pytest tests -q -rA` ran in the project `.venv`. Result: **34 passed in 47.93 s**:
- 22 in `test_app.py`, including 3 Streamlit AppTest page runs;
- 12 in `test_evaluation.py`.

### 10. Notebooks from a clean state
- **How they were run:** each notebook was loaded, all outputs and execution counts were cleared, and it was executed in a new `python3` kernel (nbclient, `.venv`).
- **Results:**

  | Notebook | Code cells | Errors |
  |---|---|---|
  | 01 | 11 | 0 |
  | 02 | 15 | 0 |
  | 03 | 9 | 0 |
  | 04 | 13 | 0 |
  | 05 | 14 | 0 |
  | 06 | 17 | 0 |

- **Byte-identical outputs:** all 97 figure and table files the notebooks write were hashed before and after. All 97 were byte-identical.
- **Not overwritten:** the executed copies were saved outside the project; the project notebooks themselves were not overwritten.
- **Scope note:** notebooks 04–06 read cached experiment results from `reports/experiments/` rather than recomputing the CV. "Clean state" here means clean kernels, not an empty cache. The heavy computations live in `scripts/run_phase5.py` and `run_phase6.py`, and the key results from them were independently re-executed (§6).

### 11. Final report accuracy
More than 40 numbers in `reports/final_report/FINAL_REPORT.md` were traced to result files: class counts, leakage probe, condition number, all CV tables, calibration results, test metrics, CIs, per-class F1, confusion counts, unseen-setting results, selective prediction, SHAP shares and ρ values. All match. **No number is wrong.** Issues found:
1. **Rounding inconsistency.** The CV standard deviation of the final model is 0.0205. The report table rounds it to ±0.020, but README, PROJECT_STATUS and the NB06 text say ±0.021. This is cosmetic.
2. **Incomplete SHAP fidelity statement.** The report's "exact additivity" is true per sub-model in log-odds space but not in probability space. The 0.164 maximum probability difference is not mentioned. A clause should be added.
3. **One unsupported causal claim.** §5.1 attributes the default LightGBM's over-confidence to "its learning rate of 0.1". The data show that tuning reduced log loss, but no experiment isolated the learning rate. "Likely" would be more accurate.

The report already discloses the other important limitations: the format and deadline are unknown, no video exists, there is no public deployment, results apply only to known settings, and the rare classes have small test n.

I have **not** edited the report. These three changes are left for your review.

### 12. Files written during this audit
- **Created:** `FINAL_AUDIT.md` (this file).
- **Rewritten by the notebook re-execution, with identical content:**
  - the 97 files in `reports/figures` and `reports/tables` (verified byte-identical);
  - `data/processed/steel_faults_labeled.csv` (values verified identical to the raw data plus split);
  - `reports/experiments/04_run_config.json` (same content; it records the run date and versions).
- **Nothing else changed:** no model, notebook, result or document other than this file was modified. Nothing was published, pushed or deployed.

## Remaining limitations and open items
1. **Demo video not recorded.** Only `docs/DEMO.md` (a script) exists.
2. **Report format and deadline unknown.** The university PDFs do not specify them. The report is in Markdown.
3. **No online deployment.** The app runs locally; a deployment guide is ready. Git is not installed on this machine.
4. **Pastry, Bumps and Other_Faults remain weak** (F1 0.62–0.72) because the classes overlap in the measured features.
5. **Valid for known production settings only.** On unseen settings, accuracy fell to 0.58 (n = 24), and grouped CV is 0.05 lower. The app routes those plates to an inspector.
6. **Rare-class test estimates are imprecise.** Stains has 14 test rows and Dirtiness 11.
7. **No plate or batch identifiers.** Some optimism from near-duplicate plates cannot be excluded.
8. **Single public dataset** (Semeion, 2010); external validity is unknown.
9. **The three report wording fixes in §11** are pending your approval.

---

## Addendum: submission preparation (2026-12-11, after the audit was approved)
The audit was approved, and the work below brought the project to its submission state. **The model file and every evaluation result are unchanged.** The sha256 is still `d983f8ff01f5157d82cc459fc980c0d52531ef1bb42cbc899688c976d3c4da02`, and the test set was not used again.

| Item | What was done | Verified by |
|---|---|---|
| Report issues 1 to 3 (§11) | All three are fixed. ±0.020 is now used everywhere: report, README, PROJECT_STATUS and the NB06 text. The 0.164 maximum probability difference is stated. The learning-rate sentence now calls the link likely but not isolated experimentally. | text search; NB06 rebuilt |
| Final report | Rewritten in academic structure: abstract, 10 sections, 5 tables, 11 figures, references and an appendix. Exported to `FINAL_REPORT.docx` (python-docx) and to `FINAL_REPORT.pdf` (Microsoft Word, 19 pages, updated contents page). | 26 key numbers matched to result files; PDF pages rendered and inspected |
| App defect | Found while recording: changing *Explain the score of* re-ran the page and cleared the prediction. Fixed with session state (D43), and a regression test was added. | test passes; seen working in the video |
| Demo video | `reports/demo/Project27_Demo.mp4`, 4 min 47 s, 1920×1080. Recorded from the running app with Playwright and Edge. The narration is a synthetic Windows voice. Captions are burned in and also provided as `.srt`. Four HTML slides frame the app. | frames extracted and inspected; every number in the narration is a verified result |
| GitHub preparation | `.gitignore` rewritten to cover environments, caches, secrets, the large reference models and the submission folder. All project files were scanned for secrets and personal data: no passwords, keys, tokens or e-mail addresses. One absolute local path in the NB01 output was removed. | grep scan |
| Streamlit Cloud | `app/requirements.txt` holds the app's dependencies only, pinned. Every dependency resolves to a Linux Python 3.14 wheel. A new, empty environment with only this file passed all 23 app tests. | pip download; pytest |
| Final checks | 6 notebooks rebuilt with 0 errors (79 code cells). `pytest`: 35 passed. The submission package was built, and its own test run passed. | see PROJECT_STATUS.md |

**Not done (needs the user):**
- Git is not installed; installing it is a system-wide change.
- Nothing was pushed to GitHub or deployed to Streamlit Cloud.
- The report title page keeps placeholders for name, ID and supervisor.

**Status of the limitations listed above:**
- Items 1, 3 and 9 are resolved: the video exists, deployment is prepared but not published, and the report fixes are applied.
- Items 4 to 8 are properties of the data and the model, and remain true.

---

## Addendum 2: interface redesign (2026-12-12)
The app was redesigned as SteelVision AI after the audit. **The model file, the preprocessing, every evaluation result and the SHAP calculation are unchanged**, and the test set was not evaluated again. The audit findings above describe the earlier interface where they mention app pages; the statements about the model, data and results still hold. Details and test results are in `UI_REDESIGN.md` and `FINAL_DELIVERY.md`.
