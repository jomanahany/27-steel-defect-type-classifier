# Experiment Log

| Date | ID | What | Data used | Result | Artefacts |
|---|---|---|---|---|---|
| 2026-12-11 | E0 | Data inspection: schema, missing values, duplicates, 20 consistency rules, target | all 1,941 rows (no learning) | 0 missing, 0 duplicates, 0 violations; 7 classes, imbalance ratio 12.2 | `notebooks/01_*`, `reports/tables/01_*` |
| 2026-12-11 | E1 | Fixed stratified 80/20 split, seed 42 | all rows | 1,552 / 389; class shares within 0.6 pp | `data/processed/split_indices.csv` |
| 2026-12-11 | E2 | EDA: distributions, outliers, Spearman/Pearson correlation, VIF (3 sets), Kruskal–Wallis, PCA | train only | see `reports/data_quality_report.md` and notebook 02 findings F1–F8 | `notebooks/02_*`, `reports/figures/02_*`, `reports/tables/02_*` |

| 2026-12-11 | P1 | Structural-copy verification (4 identities) | train | all exact (max error ≤ 5.5e-5) | `03_structural_copies.csv` |
| 2026-12-11 | P2 | Grouping proxy analysis; fold class counts, stratified vs grouped | train | 218 settings; Stains in 5 settings; 6/15 grouped folds have < 3 Stains | `03_class_setting_coverage.csv`, `03_fold_counts_*.csv` |
| 2026-12-11 | P3 | Setting-lookup leakage probe (lookup table, not a study model) | train | macro-F1 0.667 ± 0.032 random vs 0.074 ± 0.003 grouped | `03_leakage_probe.csv/.png` |
| 2026-12-11 | P4 | Preprocessor checks (fit on one train fold) | train | finite outputs; 27/23/25 columns; scaler learns from train fold only | `03_preprocessor_checks.csv` |

| 2026-12-11 | E3 | Reference floors on the 15 primary splits | train | Dummy stratified 0.136, most-frequent 0.074, setting probe 0.667 (macro-F1) | `04_cv_summary.csv` |
| 2026-12-11 | E4 | 18 default baselines (3 models × 3 feature sets × 2 weightings), RepeatedStratifiedKFold 5×3, seed 42, split hash `e477b6d7d3d0727b`; 270 fits | train | best: LightGBM 0.820 ± 0.024, RF 0.794 ± 0.029, LR 0.719 ± 0.035; feature sets n.s.; LR balanced −0.055 (p ≤ 0.017) | `reports/experiments/04_*`, `reports/tables/04_*`, NB04 |
| 2026-12-11 | E5 | Grouped CV (StratifiedGroupKFold by setting, 3 shuffles) for the best config per model + Dummy; 45 + 15 fits | train | pooled macro-F1: LightGBM 0.760, RF 0.747, LR 0.665 (drop 0.05–0.06) | `04_grouped_vs_stratified.csv` |

| 2026-12-11 | E6 | Hyperparameter search (StratifiedKFold 5, seed 42): LR grid of 33 (165 fits), RF random 40 (200 fits), LightGBM random 60 (300 fits) | train | best CV macro-F1: LR 0.731, RF 0.796, LightGBM 0.829; one-SE picks: LR alpha = 1 with L1; RF and LightGBM best = simplest within 1 SE | `05_search_*.csv` |
| 2026-12-11 | E7 | Re-score of default vs tuned on fresh RepeatedStratifiedKFold(5×3, seed 2026), paired; 105 fits | train | LightGBM 0.818 → 0.824 (p = 0.45), log loss 0.700 → 0.522 (p < 0.001); RF 0.794 → 0.797 (n.s.); LR 0.726 → 0.723 (n.s.) | `05_rescore_*`, `05_tuning_paired_tests.csv` |
| 2026-12-11 | E8 | Complexity (validation) curves, one parameter at a time; 240 fits | train | LightGBM plateau from 16 leaves / 200 rounds; RF plateau from depth 12 / leaf 2; LR flat for alpha 0.03–1 | `05_complexity_curves.csv/.png` |
| 2026-12-11 | E9 | Calibration: none / sigmoid / isotonic / temperature, inner CV(5) inside each outer fold, seed-2026 outer splits; about 720 fits | train | LightGBM + temperature: macro-F1 0.826, log loss 0.515, Brier 0.277, ECE 0.045 (n.s. vs none); RF + temperature log loss −0.047 (p = 0.04), ECE −0.047 (p < 0.001); isotonic worsens log loss | `05_calibration_*`, `05_reliability_*` |
| 2026-12-11 | E10 | Grouped CV (Phase 4 grouped splits), default vs tuned; 90 fits | train | pooled macro-F1: LightGBM 0.756 → 0.773; RF 0.747 → 0.744; LR 0.661 → 0.658 | `05_grouped_*` |
| 2026-12-11 | E11 | Error analysis (OOF): confusion, 10-NN label agreement, selective prediction | train | 82 % of LightGBM errors within Pastry/Bumps/Other; misclassified rows' neighbours carry the predicted label 40 % vs the true label 30 %; confidence ≥ 0.6 gives 78 % coverage at 0.88 accuracy | `05_knn_label_agreement.csv`, `05_selective_prediction.csv` |

| 2026-12-11 | E12 | Final fit on all 1,552 training rows: LightGBM (final), RF and LR (references), each tuned and wrapped in temperature calibration; inverse temperatures 0.75–0.89 | train | Model saved to `models/lgbm_temperature.joblib` (sha256 `d983f8ff01f5157d…`) | `models/`, `06_evaluation_plan.json` |
| 2026-12-11 | E13 | **One-time test evaluation** (389 rows); 2,000-resample bootstrap with seed 2027 | **test** | LightGBM macro-F1 0.807 [0.755, 0.848], accuracy 0.781, log loss 0.531, ECE 0.038; RF 0.804; LR 0.748; all within CV ± 2 SD; unseen-setting rows (n = 24) accuracy 0.58 | `06_test_predictions.csv`, `06_bootstrap.csv.gz`, `06_test_*` |
| 2026-12-11 | E14 | SHAP (TreeExplainer, shap 0.54.1) on test and train rows | test + train | Fidelity 99.5 %; train/test ranking ρ = 0.995; setting variables carry 27 % of attribution; agreement with LR ρ = 0.69 (Pastry) down to −0.34 (Bumps) | `06_shap_values.npz`, `06_shap_*` |

| 2026-12-11 | E15 | App verification: 34 pytest tests (inference validation rules, routing, saved model reproduces Phase 6 test probabilities to 1e-9, Streamlit AppTest on all pages); manual browser check at localhost:8501 | sample batch (28 test-set plates, features only) | all tests pass; single plate, batch (19 auto / 9 inspector at 0.60) and model pages work | `tests/test_app.py`, `docs/DEMO.md` |

| 2026-12-11 | E16 | Submission checks: regression test for the explanation-class defect (35 tests pass); clean app-only virtual environment (23/23 app tests); Linux cp314 wheel resolution for app dependencies; recorded demo from live app; all 6 notebooks rebuilt (0 errors) | train (tests), sample batch (demo) | all pass; demo 4 min 47 s | `tests/test_app.py`, `reports/demo/`, `docs/DEPLOYMENT.md` |
| 2026-12-12 | E17 | Interface redesign checks, no model work: 50 tests (35 existing, 15 new); 18 interaction checks in Microsoft Edge; six pages at 1440, 820 and 390 px; demo re-recorded | sample batch (app), saved result tables (display) | all pass; model SHA-256 unchanged (`d983f8ff01…`) | `tests/test_app_pages.py`, `UI_REDESIGN.md`, `reports/demo/` |
| 2026-12-21 | E15 | Extended analysis (`scripts/run_extras.py`): 10 algorithms + dummy on the 15 primary folds; 30 single splits; learning curves (6 sizes); feature-group ablation; permutation importance (20 shuffles); surrogate trees (depth 1–10); accuracy by segment; McNemar | train (test only to describe the fixed model) | LightGBM first, 0.826, Friedman p < 0.001, CD 3.9; single split 0.78–0.87; removing production setting −0.078; permutation vs SHAP ρ 0.81; surrogate 76 % fidelity at depth 6 | `reports/experiments/07_*`, NB07 |

Environment for E12–E14: as for E6–E11, plus shap 0.54.1 (`06_evaluation_plan.json`).

Environment for E6–E11: the same versions as E3–E5; full record in `reports/experiments/05_run_config.json` (search spaces, seeds, selection rules, fit counts). Phase 4 result files are unchanged.

Environment for E3–E5: Python 3.14.4, scikit-learn 1.10.0, LightGBM 4.7.0, numpy 2.5.5, pandas 3.1.2 (full record in `reports/experiments/04_run_config.json`). No hyperparameter tuning, SMOTE or test-set use so far.
