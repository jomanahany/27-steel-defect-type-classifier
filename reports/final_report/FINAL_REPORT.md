# Steel Defect Type Classifier

## An explainable, calibrated multiclass model and quality-control application for steel-plate surface faults

**Course:** Machine Learning, university project (Project 27)
**Author:** [Student name] · **Student ID:** [ID] · **Supervisor:** [Name]
**Date:** 21 December 2026
**Data:** UCI *Steel Plates Faults* (dataset 198, Semeion Research Center, 2010), CC BY 4.0

---

## Abstract

Steel plants record dozens of measurements for every surface defect that an automatic inspection system detects. Quality-control staff must then decide what kind of fault each defect is. This project builds a decision-support model that assigns one of seven fault types (Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, Bumps, Other_Faults) to each of 1,941 defects. Each defect is described by 27 numerical measurements.

**Methods.**
- Three different learners were compared on identical cross-validation folds: logistic regression, random forest and LightGBM.
- Model selection was based on cross-validation and grouped cross-validation, with corrected paired significance tests.
- Probabilities were calibrated with temperature scaling.
- A stratified test set of 389 plates was kept aside and used exactly once.

**Results.**
- The selected model, a tuned LightGBM with temperature scaling, reached a cross-validated macro-F1 of 0.826 ± 0.020.
- On the test set it reached macro-F1 0.807 (95 % bootstrap CI 0.755–0.848), accuracy 0.781 and a top-label calibration error of 0.038.
- Z_Scratch, K_Scatch, Stains and Dirtiness are recognised reliably (F1 ≥ 0.86).
- Pastry, Bumps and Other_Faults overlap in feature space and remain the main source of error (F1 0.62–0.72).

**Explanations and limits.**
- SHAP explanations are exact for each sub-model, and agree with the calibrated predictions for 99.5 % of test plates.
- They show that three production-setting variables (conveyor length, plate thickness, steel type) carry 27 % of the model's attribution, which limits transfer to unseen production settings.

**Deployment.** The model is deployed in a Streamlit application that:
- validates inputs;
- explains every prediction;
- routes uncertain plates, and plates from unseen settings, to a human inspector.

**Keywords:** multiclass classification, gradient boosting, probability calibration, SHAP, quality control, Streamlit.

---

## 1. Introduction

### 1.1 Problem and users
An automatic inspection system measures each surface defect on a steel plate: its position and extent, its perimeter, its luminosity, the plate's steel type and thickness, the conveyor length, and several shape indices. Classifying the defect is still a human task.

**Intended users and use.** The users are quality-control inspectors and line supervisors. They need a fast first opinion that they can trust, that comes with a reason, and that says when it is unsure. The model therefore supports the inspector and does not replace them.

### 1.2 Objectives and success criteria
| Objective | Measurable criterion |
|---|---|
| Accurate classification of all seven fault types | Macro-F1 clearly above the chance baseline, estimated with uncertainty |
| Trustworthy probabilities | Low log loss and expected calibration error (ECE); reliability diagrams close to the diagonal |
| Explanations for global behaviour and single predictions | Faithful SHAP explanations, compared with domain knowledge |
| Honest scope | Failure modes measured and stated, including performance on unseen production settings |
| Usable tool | A working application with input validation and an inspector queue |

**Why macro-F1 is the primary metric.** It weights every fault type equally, so the rare classes (Stains, Dirtiness) count as much as the frequent Other_Faults.

### 1.3 Scope
The data are tabular: 27 numeric features per defect. Image models such as CNNs or transfer learning therefore do not apply. The learning problem is single-label multiclass classification.

## 2. Data

### 2.1 Source and structure
- **Source:** the data set comes from the UCI Machine Learning Repository (dataset 198), donated by the Semeion Research Center (2010) under a CC BY 4.0 licence.
- **Size:** it contains 1,941 defects, 27 numeric features and 7 one-hot fault labels.
- **No identifiers:** the data contain no personal data and no plate or batch identifier.

**Data quality.** The data-quality review found:
- 0 missing values;
- 0 duplicate rows;
- 0 violations of 20 domain-consistency rules, for example ordered bounding boxes, valid luminosity ranges, exactly one fault flag per row and exactly one steel type per row.

**Table 1. Class distribution** (imbalance ratio 673 / 55 = 12.2).

| Fault | Plates | Share |
|---|---|---|
| Other_Faults | 673 | 34.7 % |
| Bumps | 402 | 20.7 % |
| K_Scatch | 391 | 20.1 % |
| Z_Scratch | 190 | 9.8 % |
| Pastry | 158 | 8.1 % |
| Stains | 72 | 3.7 % |
| Dirtiness | 55 | 2.8 % |

![Figure 1. Class distribution of the 1,941 defects.](../figures/01_class_distribution.png)

### 2.2 Train/test split
- **The split:** a fixed, stratified 80/20 split (seed 42) produced 1,552 training plates and 389 test plates. The class shares of the two parts differ by at most 0.14 percentage points.
- **The test set was used exactly once, in the final evaluation.** All exploration, preprocessing design, model selection, tuning and calibration used the training plates only.
- **One exception:** the initial data-quality summaries in Section 2.1 were computed on all rows before the split. They were descriptive only; nothing was fitted on them.

## 3. Exploratory data analysis
The analysis in this section used the training rows only.

**Finding 1: four features are exact functions of other features.**
- `TypeOfSteel_A400` = 1 − `TypeOfSteel_A300`.
- `LogOfAreas` = log10(`Pixels_Areas`).
- `X_Maximum` = `X_Minimum` + 10^`Log_X_Index`, and similarly for Y (maximum deviation 5.5 × 10⁻⁵).

Together with real overlap between size measurements, these copies create severe multicollinearity:
- 32 feature pairs have |ρ| ≥ 0.8;
- the condition number of the standardised features falls from about 6.2 × 10⁵ to 65 once the copies are removed.

**Finding 2: the distributions are heavily skewed and contain outliers.**
- The IQR rule flags at least one outlier in 94 % of K_Scatch rows.
- These are real, large defects rather than errors, so they were kept.
- Log transforms were applied for the linear model only.

**Finding 3: steel type separates classes.** K_Scatch and Stains occur only on A400 steel.

**Finding 4: there is a leakage risk from production settings.** The data have no plate or batch identifier. As a proxy for the production setting, we combined conveyor length, plate thickness and steel type, which gives 218 settings in the training data.
- A lookup that predicts the majority class of each setting reaches macro-F1 0.667 under random folds.
- The same lookup reaches only 0.074 when whole settings are held out.
- Random-fold estimates can therefore be optimistic for new settings. A grouped validation scheme was added for this reason (Section 4.3).
- 93.8 % of test plates come from a setting that also occurs in training.

![Figure 2. Leakage probe: majority-class lookup by production setting, random versus grouped folds.](../figures/03_leakage_probe.png)

## 4. Methodology

### 4.1 Features and preprocessing
**Feature sets.** Three feature sets were compared on the same folds:
- `full`: 27 features;
- `reduced`: 23 features, without the four exact copies;
- `reduced_eng`: 25 features, `reduced` plus two physically motivated ratios.

No difference was significant: all |Δ macro-F1| ≤ 0.007, all p > 0.24. The simplest adequate set, `reduced`, was kept.

**Pipelines.** All transformations are inside scikit-learn pipelines, so they are fitted on training folds only:
- for logistic regression, feature selection, a log10 transform of skewed features and standardisation;
- for the tree models, feature selection only.

### 4.2 Algorithms
| Model | Why it was chosen |
|---|---|
| Logistic regression (elastic-net family; L1 selected by tuning) | A linear, interpretable reference whose coefficients can be compared with SHAP |
| Random forest | A bagged tree ensemble; robust, with few assumptions |
| LightGBM | A gradient-boosted tree ensemble; strong on tabular data and handles skew and interactions natively |

A stratified dummy classifier provides the chance baseline.

### 4.3 Validation design
- **Primary scheme:** repeated stratified 5-fold cross-validation with 3 repeats (15 folds).
- **Robustness scheme:** stratified group 5-fold cross-validation by production setting.
- **Model comparisons:** the Nadeau–Bengio corrected paired t-test, which accounts for overlapping training sets. Differences of about 0.01 or less are treated as noise.

### 4.4 Class imbalance
- **Class weights.** For every model, balanced class weights were compared with no weighting.
  - The tree models benefited; for example, LightGBM's Dirtiness recall rose from 0.72 to 0.79.
  - Logistic regression lost 0.055 macro-F1 (p = 0.013), so it was left unweighted.
- **Oversampling.** SMOTE was pre-registered for use only if a rare class scored F1 below 0.70. Stains (0.95) and Dirtiness (0.84) never did, so no resampling was used.

### 4.5 Hyperparameter tuning
**Search spaces.** The searches were small, randomised and focused on regularisation:
- LightGBM: 60 candidates;
- random forest: 40 candidates;
- logistic regression: the full grid of 33.

**Search folds.** Candidates were scored on 5-fold CV of the training rows (seed 42).

**Re-scoring.** To remove the optimism of picking the best of many candidates, the best and the one-standard-error candidates were re-scored on fresh folds (seed 2026), paired with the default configuration. A one-standard-error rule preferred the simplest configuration within one standard error of the best.

### 4.6 Probability calibration
Four options were compared for each tuned model: none, sigmoid (Platt), isotonic and temperature scaling.
- **Fitting.** Each calibrator was fitted by an inner 5-fold CV inside every outer training fold.
- **Decision rule (pre-registered).** Choose the lowest log loss that does not significantly reduce macro-F1.
- **Metrics:** log loss, multiclass Brier score, top-label ECE and reliability diagrams.

### 4.7 Final evaluation protocol
1. **Plan first.** The evaluation plan was written to `06_evaluation_plan.json` before any test row was read: metrics, comparisons, bootstrap settings and subgroups.
2. **Refit.** The final model and the two reference models were refitted on all 1,552 training plates.
3. **Predict once.** The test set was predicted once. The script refuses to run a second time.
4. **Quantify uncertainty.** Uncertainty comes from 2,000 percentile-bootstrap resamples (seed 2027), paired across models.

## 5. Results

### 5.1 Baselines, tuning and calibration (cross-validation, training plates)

**Table 2. Cross-validated macro-F1 (mean ± SD over 15 paired folds) and grouped-CV macro-F1.**

| Model | Default | Tuned + temperature scaling | Grouped CV (tuned) |
|---|---|---|---|
| LightGBM | 0.818 ± 0.021 | **0.826 ± 0.020** | **0.773** |
| Random forest | 0.794 ± 0.020 | 0.793 ± 0.022 | 0.744 |
| Logistic regression | 0.726 ± 0.026 | 0.722 ± 0.027 | 0.658 |
| Dummy (stratified) | 0.136 | – | 0.142 |

**Tuning: what changed and what did not.**
- **Macro-F1 did not change significantly.** LightGBM gained 0.007 (p = 0.45), random forest 0.003 and logistic regression −0.003. No macro-F1 gain is claimed.
- **Probabilities improved substantially.** LightGBM's log loss fell from 0.700 to 0.522 (p < 0.001). The over-confidence of the default model is likely related to its higher learning rate (0.1 versus 0.03) and weaker regularisation; this explanation was not isolated experimentally.
- **Robustness improved.** Grouped CV for LightGBM rose from 0.756 to 0.773.

**Complexity.**
- The selected LightGBM uses 16 leaves, depth 8, 200 boosting rounds, learning rate 0.03 and column subsampling 0.5.
- It sits at the start of the validation plateau. Simpler settings (8 leaves or 100 rounds) cost about 0.015 macro-F1.

![Figure 3. Validation macro-F1 against model complexity for the tuned LightGBM.](../figures/05_complexity_curves.png)

**Calibration (Table 3).**
- Temperature scaling was the only method that lowered log loss for all three models.
- Isotonic regression over-fitted: it gave the worst log loss (0.628 for LightGBM) and the largest spread across folds.
- For the tuned LightGBM, temperature scaling gave the lowest log loss and reduced the pooled out-of-fold ECE from 0.044 to 0.017.

**Table 3. Calibration of the tuned LightGBM (15 folds, mean).**

| Calibration | Macro-F1 | Log loss | Brier | ECE (per fold) |
|---|---|---|---|---|
| None | 0.824 | 0.522 | 0.280 | 0.055 |
| Sigmoid | 0.825 | 0.528 | 0.279 | 0.063 |
| Isotonic | 0.825 | 0.628 | 0.277 | 0.041 |
| **Temperature** | **0.826** | **0.515** | **0.277** | 0.045 |

**Model selection.** The tuned, temperature-scaled LightGBM was selected. Against the equally treated random forest, it is better by:
- 0.033 macro-F1 (p < 0.001);
- 0.073 log loss (p < 0.001);
- 0.029 grouped-CV macro-F1.

### 5.2 Final model
`CalibratedClassifierCV(method="temperature", cv=StratifiedKFold(5), ensemble=True)` wraps a pipeline containing:
- selection of 23 features;
- `LGBMClassifier(num_leaves=16, max_depth=8, n_estimators=200, learning_rate=0.03, min_child_samples=5, colsample_bytree=0.5, subsample=1.0, reg_lambda=0, class_weight="balanced")`.

It was trained on the 1,552 training plates and saved as `models/lgbm_temperature.joblib`. The file's SHA-256 is recorded in `models/model_card.json`.

### 5.3 Held-out test results (389 plates, single use)

**Table 4. Test performance, with 95 % bootstrap confidence intervals for macro-F1.**

| Model | Macro-F1 [95 % CI] | Accuracy | Log loss | Brier | ECE | ROC-AUC (OvR, macro) |
|---|---|---|---|---|---|---|
| **LightGBM + temperature (deployed)** | **0.807** [0.755, 0.848] | **0.781** | **0.531** | **0.286** | 0.038 | **0.966** |
| Random forest + temperature | 0.804 [0.755, 0.845] | 0.774 | 0.588 | 0.305 | 0.037 | 0.961 |
| Logistic regression + temperature | 0.748 [0.688, 0.793] | 0.730 | 0.719 | 0.380 | 0.058 | 0.938 |

- **The test results agree with validation.** Every test metric of every model lies within the cross-validation mean ± 2 SD. For example, LightGBM's macro-F1 is 0.826 in CV and 0.807 on test. There is no sign of over-fitting to the validation procedure.
- **LightGBM and random forest are tied on test macro-F1.** The paired difference is +0.003, 95 % CI [−0.029, 0.032].
- **LightGBM's probabilities are better.** Its log loss is lower by 0.058, CI [−0.098, −0.022].
- **The test set was not used for model choice.** The choice rests on the larger, paired cross-validation evidence (Section 5.1).

![Figure 4. Test scores compared with the cross-validation distribution.](../figures/06_test_vs_cv.png)

**Table 5. Per-class test results of the deployed model.**

| Fault | Precision | Recall | F1 [95 % CI] | Test plates |
|---|---|---|---|---|
| Z_Scratch | 0.972 | 0.921 | 0.946 [0.88, 0.99] | 38 |
| K_Scatch | 0.973 | 0.910 | 0.940 [0.90, 0.98] | 78 |
| Stains | 0.857 | 0.857 | 0.857 [0.67, 0.97] | 14 |
| Dirtiness | 0.900 | 0.818 | 0.857 [0.67, 1.00] | 11 |
| Other_Faults | 0.724 | 0.719 | 0.721 [0.66, 0.78] | 135 |
| Bumps | 0.699 | 0.716 | 0.707 [0.62, 0.78] | 81 |
| Pastry | 0.564 | 0.688 | 0.620 [0.47, 0.75] | 32 |

![Figure 5. Test confusion matrix of the deployed model (counts and row percentages).](../figures/06_test_confusion.png)

**Main confusions (true → predicted):**
- Other_Faults → Bumps: 22
- Bumps → Other_Faults: 18
- Other_Faults → Pastry: 12
- Pastry → Other_Faults: 8

![Figure 6. Reliability of the predicted probabilities on the test set.](../figures/06_test_reliability.png)

### 5.4 Error analysis
**Most errors involve three classes.** In cross-validation, 82 % of LightGBM's errors fall within Pastry, Bumps and Other_Faults.

**These classes overlap in feature space.** For a misclassified plate from these classes, its 10 nearest training neighbours carry the predicted label more often (median 40 %) than the true label (median 30 %). The engineered features of Section 4.1 did not separate them, and Other_Faults is by definition a heterogeneous catch-all.

**Using confidence instead of more feature engineering.** Rather than force further feature engineering, the calibrated confidence is used to route uncertain plates to an inspector:
- The threshold of 0.60 was chosen in cross-validation on the training plates: 78 % coverage at 0.88 accuracy.
- On the test set, the same threshold auto-sorts 79 % of plates at 0.87 accuracy, against 0.78 accuracy when every plate is sorted automatically.

![Figure 7. Selective prediction: accuracy against the share of plates sorted automatically (cross-validation).](../figures/05_selective_prediction.png)

## 6. Explainability (SHAP)

### 6.1 Method and faithfulness
**How the explanations are computed.** The deployed model averages five temperature-scaled LightGBM sub-models.
1. TreeSHAP is applied to each sub-model in log-odds space.
2. Each sub-model's values are multiplied by its inverse temperature (0.75–0.89).
3. The results are averaged across the five sub-models.

**Checks:**
- **Exact for each sub-model.** For each sub-model, the base value plus the SHAP values reproduces the raw score to within 10⁻¹⁴.
- **Close to the deployed predictions, but not always identical.** The deployed model averages probabilities, while the explanation averages scaled log-odds, so the two are not identical. The aggregated explanation selects the same class as the deployed model for 99.5 % of test plates. The mean absolute probability difference is 0.003, with a maximum of 0.164 on a single plate.
- **Stable.** The global importance ranking on training and test plates is almost identical (Spearman ρ = 0.995).

### 6.2 Global and class-specific behaviour
**Most important features overall** (mean |SHAP|):
1. Steel_Plate_Thickness
2. Length_of_Conveyer
3. X_Minimum
4. TypeOfSteel_A300
5. Minimum_of_Luminosity
6. Orientation_Index
7. Edges_Y_Index
8. Square_Index

![Figure 8. Global feature importance (mean |SHAP|) of the deployed model.](../figures/06_shap_global.png)

The class-specific drivers agree with domain intuition:

| Fault | Strongest drivers | Interpretation |
|---|---|---|
| Pastry | Edges_Y_Index, Orientation_Index, Minimum_of_Luminosity | Edge shape and orientation of the defect |
| Stains | Pixels_Areas, Sum_of_Luminosity | Small regions with characteristic brightness |
| Dirtiness | Square_Index, Y_Minimum, X_Minimum | Shape and position on the plate |
| K_Scatch | Steel_Plate_Thickness, Outside_X_Index, Log_X_Index | Thickness and extent along X |
| Z_Scratch | TypeOfSteel_A300, Length_of_Conveyer, Steel_Plate_Thickness | Mostly production setting (see Section 6.4) |

![Figure 9. Per-class SHAP importance.](../figures/06_shap_per_class.png)

### 6.3 Local explanations
The application explains every individual prediction for any selected class. In the example in Figure 10:
- **The prediction.** The model predicts Stains with 83.4 % confidence.
- **The main reasons.** The small defect area (`Pixels_Areas` = 12) and the total luminosity are the strongest positive contributions.
- **The runner-up.** The class can be switched to explain why the runner-up (Bumps, 7 %) lost.

![Figure 10. Local explanation in the application: plate P003 predicted as Stains.](../demo/screenshots/02b_shap_stains.png)

### 6.4 Comparison with a linear model, and bias
**Agreement with logistic regression.** The SHAP ranking agrees with the coefficient ranking of logistic regression for Pastry (ρ = 0.69), Dirtiness (0.55) and Z_Scratch (0.44). It does not agree for K_Scatch (0.04), Other_Faults (0.02), Stains (0.21) or Bumps (−0.34). These are classes where correlated size features can substitute for each other, and where the linear model is weaker.

**Shortcut risk from the production setting.** Conveyor length, plate thickness and steel type are 3 of the 23 inputs (13 %), but they carry 27 % of the total attribution, and 54 % for Z_Scratch.
- **Partly real signal.** Under grouped cross-validation, Z_Scratch still scores F1 0.88.
- **Partly a failure to transfer.** On the 24 test plates whose setting never occurs in training, accuracy was 0.58, against 0.80 on known settings. This is an anecdotal result, since n = 24.
- **Response.** The variables were kept and the model's scope was documented. The application sends plates from unseen settings to an inspector automatically.

## 7. Quality-control application
The Streamlit application, named **SteelVision AI** (`app/streamlit_app.py`), loads the saved pipeline and never retrains it. It accepts the same 27-column schema as the training data. It works on supplied measurements only: it does not analyse images and is not connected to a production line.

**Overview page.** It introduces the system, its key figures and the steps from measurement to decision.

**Prediction studio.**
- **Input:** a form for the 27 measurements, or a choice of example plate.
- **Prediction:** the predicted fault, its calibrated confidence, the runner-up, all seven probabilities with the review threshold, and a downloadable report.
- **Explanation:** a SHAP chart for any chosen class, with a note when production-setting variables dominate.

**Batch queue.**
- **Input:** a CSV upload (a template and a 28-plate example are provided).
- **Validation:** every row is checked and invalid rows are rejected individually.
- **Output:** a review queue sorted by confidence, with an automatic decision for each plate (auto-sort or send to inspector) and a CSV export.

**AI insights page.** It shows the global, per-fault and per-plate SHAP explanations of Section 6.

**Quality insights page.** It shows patterns in the historical data set, such as fault frequencies and the spread of each measurement.

**Model performance page.** It shows the test metrics with confidence intervals, the per-class results, the confusion matrix, the reliability diagram, and the limitations.

**Input validation.**
- *Errors* reject a row:
  - missing columns;
  - non-numeric, missing or infinite values;
  - a binary flag that is not 0 or 1, or both steel types set;
  - reversed bounding boxes;
  - non-positive area or thickness;
  - indices outside their valid range.
- *Warnings* keep the row but flag it:
  - values outside the training range;
  - inconsistent derived measurements.

**Routing rule.** A plate goes to the inspector if its confidence is below the threshold the user sets (default 0.60), or if its production setting was not seen in training.

![Figure 11. Batch queue with the example batch: 28 plates, 19 sorted automatically, 9 sent to the inspector.](../demo/screenshots/06_batch_queue.png)

**Verification.**
- **Automated tests.** 50 tests pass. They check:
  - the metrics, the split and the pipelines;
  - every validation rule;
  - the routing rule;
  - that the saved model reproduces the reported test probabilities exactly;
  - that the metrics shown in the application equal the saved results;
  - all six pages, through Streamlit's AppTest, including a regression test for a defect found while recording the demonstration.
- **Demonstration video.** A narrated recording of the running application is included (`reports/demo/Project27_Demo.mp4`).

## 8. Discussion and limitations
1. **Three classes remain hard.** Pastry, Bumps and Other_Faults reach F1 0.62–0.72. Their measurements overlap, and Other_Faults is a catch-all label. Progress probably needs new information, such as image texture or plate and batch identifiers, rather than more modelling.
2. **Known production settings only.** Grouped cross-validation is 0.05 lower than random-fold CV, and accuracy on unseen test settings was 0.58. The model should be re-validated before it is used on a new line, a new thickness range or another plant.
3. **Small rare-class test samples.** Stains has 14 test plates and Dirtiness 11, so their test F1 intervals are wide (about 0.67–1.0).
4. **No grouping identifiers.** The production-setting proxy is coarser than a true plate or batch identifier, so some optimism from near-duplicate plates cannot be ruled out.
5. **Explanations describe the model, not physical causes.** Correlated measurements can share or exchange attribution.
6. **External validity is unknown.** All data come from a single public data set (Semeion, 2010).

## 9. Reproducibility
- **Environment:**
  - Python 3.14.4 in a project-local virtual environment, with all versions pinned in `requirements.txt`.
  - Key packages: scikit-learn 1.10.0, LightGBM 4.7.0, shap 0.54.1 and Streamlit 1.68.0.
  - Tools used only to build the report and the video are listed in `requirements-dev.txt`.
- **Seeds:** 42 for the split, cross-validation and models; 2026 for re-scoring; 2027 for the bootstrap.
- **Rebuilding:**
  - `scripts/build_notebooks.py` regenerates notebooks 01–06 with all figures and tables.
  - `scripts/run_phase5.py` (tuning and calibration) and `scripts/run_phase6.py` (final fit, single test evaluation, SHAP) contain the heavy computations, whose results are cached in `reports/experiments/`.
- **Audit:** an independent audit (`FINAL_AUDIT.md`) re-ran the tests and the notebooks, recomputed the test metrics, refitted the final model from its recipe (identical probabilities), and repeated its cross-validation (identical macro-F1, 0.8258).
- **Decision records:**
  - `DECISIONS.md`: every design decision;
  - `EXPERIMENT_LOG.md`: every experiment;
  - `REQUIREMENTS_CHECKLIST.md`: how the course requirements are covered.

## 10. Conclusion
**Main result.** A calibrated LightGBM model classifies steel-plate defects with a held-out macro-F1 of 0.807, about six times the chance level of 0.136.

**What the model does well.**
- It recognises distinctive fault types reliably.
- Its probabilities are well calibrated, so about 79 % of plates can be sorted automatically at 87 % accuracy, with the rest sent to an inspector.
- Its explanations are faithful and largely physically sensible.

**Where it is weak.**
- Pastry, Bumps and Other_Faults are confused with each other.
- It relies partly on production-setting variables.

Both weaknesses are measured, reported and handled in the application rather than hidden.

## 11. Going further: extra analysis
Suggested by the teaching assistant and done in `scripts/run_extras.py` and notebook 07. **Nothing in this section changes the deployed model**, its features, calibration or threshold. The test set is used only to describe the fixed model.

### 11.1 Comparing ten models
Ten algorithms were trained on the same 15 folds and the same 23 features: LightGBM, soft voting (LightGBM + Random Forest + SVM), Random Forest, Extra Trees, SVM, k-NN, an MLP, Logistic Regression, a decision tree and Naive Bayes, plus a dummy floor.

- LightGBM is first (macro-F1 0.826, mean rank 1.5). Soft voting 0.818 (p = 0.35 against LightGBM), Random Forest 0.793, Extra Trees 0.789, SVM 0.781, the others 0.63–0.75.
- Friedman test p < 0.001; Nemenyi critical difference 3.9 ranks. LightGBM, soft voting, Random Forest and Extra Trees form the top group.
- Every model finds Z_Scratch, K_Scatch and Stains easy and Pastry, Bumps and Other_Faults hard; about 10 % of training plates are wrong for all six strongest models.
- ROC-AUC exceeds 0.90 for every class, but average precision is only 0.71 (Pastry) and 0.74 (Bumps).
- McNemar on the test predictions: LightGBM vs Random Forest p = 0.73; both beat Logistic Regression (p = 0.024, 0.036).

![Ten models in cross-validation](../figures/07_benchmark.png)
![Mean ranks and critical difference](../figures/07_critical_difference.png)

### 11.2 Cross-validation: before and after
- Thirty single 80/20 splits put LightGBM anywhere from 0.78 to 0.87; the cross-validation standard error is about 0.005. Random Forest matched LightGBM in only 3 % of single splits.
- Learning curves: LightGBM rises from 0.61 (10 % of the data) to 0.83 and is still rising; Logistic Regression plateaus early (high bias).

![Single splits against cross-validation](../figures/07_holdout_vs_cv.png)
![Learning curves](../figures/07_learning_curves.png)

### 11.3 More explainable AI
- **Ablation:** without the production setting macro-F1 falls by 0.078 (Z_Scratch −0.26); without position by 0.032 (Dirtiness −0.10); size, luminosity and shape can each be removed at almost no cost because correlated features replace them.
- **Permutation importance** agrees with SHAP (Spearman 0.81). Shuffled as groups: production setting −0.24, shape −0.21, size −0.11.
- **Surrogate tree:** a depth-6 tree (23 rules) agrees with the model on 76 % of test plates.
- **SHAP map (t-SNE):** Z_Scratch, K_Scatch and Stains form separate islands; Bumps, Other_Faults and Pastry share one region, where almost all errors are.

![Ablation by class](../figures/07_ablation_per_class.png)
![Permutation importance](../figures/07_permutation.png)
![SHAP map](../figures/07_shap_map.png)

### 11.4 Where the model is good and where it is not
- **Strong:** largest 25 % of defects (96 % correct), defects near the strip edge (90 %), frequent production settings (87 %), thin plates (86 %), predictions with ≥ 90 % confidence (99 %, on 39 % of plates).
- **Weak:** plates 81–150 thick (66–69 %), rare settings (68 %; test 61 %) and unseen ones (test 58 %), A300 steel (75 %), small defects (73 %), predictions with 40–60 % confidence (52 %).
- The app's new **Model comparison** and **Strengths & weaknesses** pages show these results.

![Accuracy by group](../figures/07_slices.png)

## References
1. Buscema, M., Terzi, S., & Tastle, W. (2010). *Steel Plates Faults* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5J88N
2. Ke, G., Meng, Q., Finley, T., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30*.
3. Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32.
4. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of ICML 2017* (temperature scaling).
5. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.
6. Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence, 2*, 56–67.
7. Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281.
8. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

## Appendix A. Deliverables
| Item | Location |
|---|---|
| Notebooks 01–07 (executed) | `notebooks/` |
| Source code | `src/steel_defects/`, `scripts/` |
| Final model and model card | `models/lgbm_temperature.joblib`, `models/model_card.json` |
| Application | `app/streamlit_app.py` (launch: `.venv\Scripts\streamlit run app\streamlit_app.py`) |
| Tests | `tests/` (`python -m pytest -q`) |
| Figures and tables | `reports/figures/`, `reports/tables/` |
| Demonstration video | `reports/demo/Project27_Demo.mp4` (captions: `.srt`) |
| Audit | `FINAL_AUDIT.md` |
