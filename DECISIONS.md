# Decisions Log

| # | Decision | Why | Status |
|---|---|---|---|
| D1 | Tabular multiclass classification (UCI Steel Plates Faults: 1,941 rows, 27 numeric features, 7 one-hot classes, verified) | Official brief names this dataset; it has no images | Approved (Phase 1) |
| D2 | No CNNs, transfer learning or image processing | Not applicable to tabular data | Approved |
| D3 | Models: Logistic Regression, Random Forest, LightGBM | Three different families: linear, bagging, boosting | Approved |
| D4 | Stratified 80/20 hold-out (seed 42), used once at the end; stratified 5-fold CV on train | Small, imbalanced data | Approved; split created in Phase 2 |
| D5 | Primary metric macro-F1; also accuracy, macro P/R, weighted-F1, per-class F1 | Rare classes hidden by accuracy | Approved |
| D6 | Class weights first; SMOTE only inside training folds and only if CV justifies it | Avoid leakage and synthetic noise | Approved |
| D7 | SHAP global, per-class and local explanations | Requirement 07 | Approved |
| D8 | Check calibration; calibrate only if it helps on CV | Requirements 06 and 08 | Approved |
| D9 | No cleaning changes: keep all rows and values | 0 missing, 0 duplicates, 0 rule violations | Phase 2 |
| D10 | Keep all outliers (no capping or removal) | They are physically valid and define K_Scatch (94 % of its rows) | Phase 2 |
| D11 | EDA on training rows only; split indices persisted | Prevents test information from shaping decisions | Phase 2 |
| D12 | No feature removed in Phase 2; structural copies documented for a Phase 3 CV decision | Approved rule: do not drop correlated features automatically | Phase 2 |
| D13 | Use a project-local `.venv` on Python 3.14.4 with pinned versions | User instruction: no system-wide changes | Phase 2 |
| D14 | One package `src/steel_defects/` with flat modules instead of 6 empty subfolders | Avoid empty folders; split into subpackages only if modules grow | Phase 2 |
| D15 | Default feature set `reduced` (23): drop A400, LogOfAreas, X_Maximum, Y_Maximum | Each is an exact function of kept features (error ≤ 5.5e-5), so no information is lost; removes singularity; cleaner SHAP; fewer app inputs. full vs reduced still compared in CV | Phase 3 |
| D16 | Candidate engineered set `reduced_eng` (+Mean_Luminosity, Luminosity_Range) | Sum_of_Luminosity is ρ 0.98 with area, which hides brightness; stateless formulas | Phase 3 |
| D17 | LR: log10 on 8 heavy-tailed features + StandardScaler; trees: no transform | Skew 2.2–5.3 → ≤ 1.0; trees are invariant to monotone maps; SHAP stays in physical units | Phase 3 |
| D18 | Production setting (conveyor × thickness × steel type) as the grouping proxy; Y-gap clusters rejected | No plate ID; Y-neighbour concordance only 0.715 vs 0.664 random | Phase 3 |
| D19 | Primary = RepeatedStratifiedKFold 5×3 (selection); secondary = StratifiedGroupKFold by setting ×3 on pooled OOF (robustness and tie-break) | Setting-lookup probe: 0.67 random vs 0.07 grouped; grouped folds can contain 0 Stains | Phase 3 |
| D20 | Keep the approved stratified test split; state its scope as "known settings" | 93.8 % of test rows share a setting with train; the test set stays untouched | Phase 3 |
| D21 | Imbalance: compare None vs balanced weights for every model; SMOTE only if rare-class F1 < 0.70 and the gain is > 1 SE | Approved strategy, made testable | Phase 3 |
| D22 | No decision-threshold optimisation by default | 44–58 rare-class rows would overfit thresholds | Phase 3 |
| D23 | Success criteria: beat Dummy and the setting-lookup probe (0.67); every class F1 ≥ 0.50; report the grouped drop | Measurable and set before training | Phase 3 |
| D24 | Adopt `reduced` (23) for all models; `reduced_eng` not adopted | No feature-set difference is significant (all \|Δ\| ≤ 0.007, p ≥ 0.24); parsimony | Phase 4 |
| D25 | LR unweighted; RF and LightGBM `balanced` | LR balanced −0.055 (p ≤ 0.017; over-predicts Dirtiness, precision 0.30); trees balanced +0.005–0.011 (n.s.) but Dirtiness recall 0.72 → ~0.79 | Phase 4 |
| D26 | LightGBM and RF both go to tuning; LR as interpretable reference (tune C only) | LightGBM − RF = +0.026, p = 0.071 (not significant); RF better on Dirtiness under grouped CV | Phase 4 |
| D27 | Skip SMOTE | Pre-registered trigger (rare-class F1 < 0.70) not met: Stains 0.945, Dirtiness 0.836 | Phase 4 |
| D28 | Phase 5 focus: regularisation (default LightGBM ≈ 21k leaves on 1.2k rows), the Pastry/Bumps/Other_Faults confusion, calibration (log loss 0.71 vs AUC 0.96) | Main error mode and over-parameterisation identified in E4 | Phase 4 |
| D29 | Treat differences < ~0.01 macro-F1 as noise | Repeat-to-repeat range up to 0.029; top config changes between repeats | Phase 4 |
| D30 | Small, regularisation-centred search spaces (LightGBM 60, RF 40 random draws; LR 33-point grid over alpha = 1/C and L1 ratio). Tune on StratifiedKFold(5, seed 42); re-score on fresh RepeatedStratifiedKFold(5×3, seed 2026), paired with the defaults | Limits selection optimism; the user asked for modest spaces | Phase 5 |
| D31 | One-SE rule: choose the lowest-capacity candidate within 1 SE of the best, unless it is significantly worse on re-scoring | Prefer simpler models when the evidence does not separate them | Phase 5 |
| D32 | Adopt the tuned configurations (LR: alpha = 1, L1; RF: depth 12, leaf 2, max_features 0.33, 600 trees, balanced_subsample; LightGBM: 16 leaves, depth 8, 200 rounds, lr 0.03, colsample 0.5, min_child 5). **No macro-F1 gain is claimed** (all p ≥ 0.45) | LightGBM log loss −0.178 (p < 0.001); grouped macro-F1 +0.017; it sits at the start of the validation plateau | Phase 5 |
| D33 | Calibration: temperature scaling via `CalibratedClassifierCV(cv=5)`, fitted inside the training folds. Sigmoid and isotonic rejected | Pre-registered rule (lowest log loss with no significant macro-F1 loss). Isotonic worsens log loss (over-fits); sigmoid never helps. For LightGBM the gain is small and not significant | Phase 5 |
| D34 | No new feature engineering for Pastry/Bumps/Other_Faults; propose confidence-based routing to an inspector in the app instead | 82 % of errors fall within the trio; 10-NN evidence shows overlap in feature space; Phase 4 engineered features had no effect | Phase 5 |
| D35 | **Recommended final model: tuned LightGBM + temperature scaling** (pending user approval) | vs tuned and calibrated RF: macro-F1 +0.033 (p < 0.001), log loss −0.073 (p < 0.001), best grouped CV score (0.773), about 5× faster | Phase 5 |
| D36 | Evaluation plan fixed before the test set was read; the test set is predicted once and the script refuses a second run; RF and LR are evaluated alongside as references only | Keeps the test estimate unbiased; the user required that the test set be used only once | Phase 6 |
| D37 | Explain the deployed model with TreeSHAP on each calibrated sub-model × its inverse temperature, averaged | Exact for the tempered logits of each sub-model; 99.5 % agreement on the predicted class with the calibrated probabilities | Phase 6 |
| D38 | Keep the production-setting variables (thickness, conveyor length, steel type); document the scope as known settings | They carry 27 % of SHAP attribution and are partly a shortcut, but they are also genuine domain signal (Z_Scratch still scores 0.88 under grouped CV). Removing them would cost accuracy in the target scope | Phase 6 |
| D39 | Final reported performance = test macro-F1 0.807 [0.755, 0.848]; no further model changes after the test set was seen | Test is within ±2 SD of CV; LightGBM and RF are tied on test macro-F1, so the selection rests on the CV evidence (D35) | Phase 6 |
| D40 | App validates inputs before prediction: hard errors reject only the offending row; out-of-training-range values and inconsistent derived measurements are warnings | Garbage in must not silently produce a confident prediction; a batch should not fail because of one bad row | Phase 7 |
| D41 | App routes a plate to the inspector if confidence < a user-set threshold (default 0.60) **or** its production setting was not seen in training | Calibrated confidence is informative (Phase 5/6); unseen settings are the known failure mode (D38). The threshold is a business choice and is not tuned on the test set | Phase 7 |
| D42 | Version only the deployed model; reference models are reproducible and git-ignored (RF is about 126 MB) | GitHub file limit and Streamlit Cloud size; the app needs only the LightGBM pipeline | Phase 7 |
| D43 | Keep the last classified plate in session state; clear it when another example plate is chosen | While recording the demo, changing the explained class re-ran the page and cleared the prediction (a usability defect). Model and results are unaffected; regression test added | Submission |
| D44 | Separate, app-only `app/requirements.txt` for Streamlit Cloud; research and tooling dependencies stay in `requirements.txt` / `requirements-dev.txt` | Community Cloud reads the dependency file next to the entry point first; a lean file builds faster. Verified: clean install passes all app tests; Linux Python 3.14 wheels exist for every package | Submission |
| D45 | Demo video recorded automatically from the live app (Playwright + Edge, DevTools screencast) with a synthetic Windows voice and burned-in captions, and labelled as such | Reproducible, readable 1080p recording without a human narrator; the narration only states verified numbers | Submission |
| D46 | Redesign the app as SteelVision AI: dark graphite and steel surfaces, one orange accent, six pages, CSS-only animation, no new dependency | Requested by the user. Changes are limited to `app/`, the theme file and tests; `src/`, the model and all results are untouched | UI redesign |
| D47 | Charts use two series colours only: orange (deployed model, selected fault, push toward) and blue (comparison, push away) | Orange and blue pass a colour-vision-deficiency check on the dark surface; adding a grey third series failed it | UI redesign |
| D48 | Performance and insights pages read every score from the saved result tables, and a test compares the displayed metrics with those tables | A design change must never be able to alter a reported metric | UI redesign |
| D49 | The hero plate is an illustration with real measurements and a real model output, and its caption says so; Quality insights is labelled as historical data | The model works on supplied measurements; the interface must not suggest image analysis or live monitoring | UI redesign |
| D50 | Do not version the two course PDFs in `docs/university/` | They are the university's documents, not part of the project's own work; they stay on the local disk | GitHub |
