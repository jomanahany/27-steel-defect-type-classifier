# Project 27: Requirements Checklist

Sources: `docs/university/ML_Project_Ideas.pdf` (entry #27) and `docs/university/ML_Project_Requirements_Final.pdf` (sections 01–08 + Final Submission).
**M** = mandatory · **O** = optional · **X** = our extra. ☑ done · ◐ partly · ☐ todo. Each ☑ points to its evidence.

## Project 27 brief
| | Requirement | Type | Evidence |
|---|---|---|---|
| ☑ | Multiclass classification of steel plate fault categories | M | NB04–NB06; test macro-F1 0.807 |
| ☑ | Data: UCI Steel Plate Faults | M | `data/README.md` |
| ☑ | XAI: compare defect drivers across classes | M | `06_shap_per_class.png`, `06_shap_direction_trio.png`, NB06 §6 |
| ☑ | QC sorting dashboard | M | `app/streamlit_app.py` (batch review queue) |
| ☑ | Inspect class balance and correlated quality indicators | M | NB01 §4, NB02 §4–5 |
| ☑ | Baseline + competing algorithms; SHAP/permutation; state app limitations | M | NB04 (Dummy + 3 models), NB06 SHAP, app 'Model performance' page |

## 01 Problem definition & data understanding
| | Requirement | Type | Evidence |
|---|---|---|---|
| ☑ | Problem, users, why ML | M | NB01 intro |
| ☑ | Objectives, output, measurable success criteria | M | `docs/METHODOLOGY.md` §1 |
| ☑ | Source, collection, license, limitations | M | NB01 intro, `reports/data_quality_report.md` |
| ☑ | Random records, shape, dtypes, columns, stats, unique counts | M | NB01 §1–2 |
| ☑ | Task type, target, inputs | M | NB01 §4 |
| ☑ | Target balance | M | `01_class_distribution.csv/.png` |
| ☑ | IDs, personal identifiers, leakage | M | NB01 §6 |
| ☑ | Who benefits / app usage | M | NB01 intro |

## 02 Data cleaning
| | Requirement | Type | Evidence |
|---|---|---|---|
| ☑ | Missing values: found + justified | M | 0 missing (NB01 §2) |
| ☑ | Duplicates | M | 0 (NB01 §5) |
| ☑ | Invalid values / types / labels (incl. one-hot sanity) | M | 20 rules, 0 violations (NB01 §3) |
| ☑ | Outliers via IQR / Z / plots; keep/remove justified | M | NB02 §3, D10 |
| ☑ | Before/after quality evidence | M | NB01 summary; no change needed |

## 03 EDA
| | Requirement | Type | Evidence |
|---|---|---|---|
| ☑ | Histograms, boxplots, count plots | M | `02_histograms_*`, `02_boxplots`, `02_steel_type_by_class` |
| ☑ | Skewness / kurtosis / transformations | O | `02_descriptive_stats.csv`, log histograms |
| ☑ | Correlation heatmap, scatter, feature-vs-target, GroupBy | M | NB02 §4, §6 |
| ☑ | VIF | M | NB02 §5 |
| ☑ | Unusual patterns, invalid combinations, rare categories | M | NB01 §3, §6; NB02 findings |
| ☑ | PCA | O | `02_pca_scatter` |
| ☑ | ≥3 evidence-based findings, figures explained, linked to design + risks | M | NB02 findings F1–F8 |
| ☐ | Automated EDA report / dashboard | O | not done (optional); NB02 covers the EDA |

## 04 Preprocessing
| | Requirement | Type | Evidence |
|---|---|---|---|
| ☑ | Define X, y | M | `features.py` feature sets; NB03 |
| ☑ | Stratified train/test split | M | `split_indices.csv` |
| ☑ | Transforms fit on train only (Pipelines) | M | Pipelines checked (NB03 §5) and used in every CV fit, in calibration and in the final model; scaler test in `test_evaluation.py` |
| ☑ | New features if justified; record changes | M | NB03 §1, D15–D16 |
| ☑ | With vs without new features | M | E4: full / reduced / reduced_eng, paired tests (`04_paired_tests.csv`) |
| ☑ | Imbalance handled without leakage | M | class weights inside the estimator; weighted vs unweighted compared (D25); SMOTE not triggered (D27) |

## 05 Models
| | Requirement | Type | Evidence |
|---|---|---|---|
| ☑ | 3 meaningfully different algorithms, justified | M | METHODOLOGY §5 |
| ☑ | Consistent features and pipelines for a fair comparison | M | same 15 splits, same feature sets (NB04) |
| ☑ | Default baselines before tuning | M | E4 |
| ☑ | Validation scores, runtime, complexity | M | `04_cv_summary.csv` (fit_seconds, complexity) |
| ☑ | Appropriate CV | M | repeated stratified 5×3 + grouped check |
| ☑ | Documented tuning on training data | M | E6; `05_run_config.json` (spaces, seeds, rules); `05_search_*.csv` |
| ☑ | Default vs tuned comparison; justify selection | M | E7; `05_baseline_vs_tuned.csv`, `05_tuning_paired_tests.csv`; D30–D35 |

## 06 Evaluation, error analysis, reliability
| | Requirement | Type | Evidence |
|---|---|---|---|
| ☑ | Calibration (reliability diagrams, Brier, log loss, ECE), leakage-free | M | E9; `05_calibration_*`, `05_reliability_diagrams.png` |
| ☑ | Error analysis on CV predictions | M | E11; NB05 §7 |
| ☑ | Stability across repeats, grouped robustness | M | `05_repeat_stability.csv`, E10 |
| ☑ | Metrics + confusion matrix on the test set, used once | M | E12–E13; plan fixed before the test (`06_evaluation_plan.json`); `06_test_*` |

## 07 XAI
| | Requirement | Type | Evidence |
|---|---|---|---|
| ☑ | SHAP global + per-class + local, plain-language charts | M | E14; `06_shap_*.png`, NB06 §6 |
| ☑ | Fidelity of explanation to the deployed (calibrated) model | X | 99.5 % agreement on the predicted class (`06_shap_fidelity.json`) |
| ☑ | Comparison with an interpretable model; domain plausibility; bias/shortcut and limitations | M | `06_shap_vs_logreg.csv`, `06_shap_setting_share.csv`, NB06 findings |

## 08 Streamlit app & deployment
| | Requirement | Type | Evidence |
|---|---|---|---|
| ☑ | Saved full pipeline (same 27-column schema; feature selection inside) | M | `models/lgbm_temperature.joblib`, `model_card.json` |
| ☑ | QC UI with input validation and friendly errors | M | `app/streamlit_app.py`, `src/steel_defects/inference.py` (D40); `tests/test_app.py` |
| ☑ | Prediction + XAI; probabilities shown because they are calibrated | M | Prediction studio and batch queue (SHAP per plate); ECE 0.038 on test |
| ☑ | Local launch (verified); cloud deployment prepared | M | `docs/DEPLOYMENT.md`; public deployment left to the owner |
| ☑ | Batch CSV upload → sorted QC queue with inspector routing | X | Batch page (D41) |

## Final submission
| | Requirement | Type | Evidence |
|---|---|---|---|
| ☑ | Organized code; dataset provenance; dependency file | M | `src/`, `app/`, `tests/`, `data/README.md`, `requirements.txt` (all pinned) |
| ☑ | Written workflow: objectives, EDA findings, cleaning + feature choices | M | `reports/final_report/FINAL_REPORT.md` §1–4 |
| ☑ | Baseline/tuned comparison, error analysis, reliability, XAI | M | NB04–NB06; `reports/final_report/FINAL_REPORT.md` |
| ☑ | Saved model, working app, launch guide, short demo | M | `models/lgbm_temperature.joblib`; `app/`; `docs/DEPLOYMENT.md`; demo video `reports/demo/Project27_Demo.mp4` (recorded from the running app, synthetic narration, captions) |

## Extras suggested by the teaching assistant (not required)
| | Requirement | Type | Evidence |
|---|---|---|---|
| ☑ | Explainable AI beyond SHAP: ablation, permutation importance, surrogate tree, SHAP map | X | NB07 §3; report §11.3 |
| ☑ | Cross-validation compared with a single split (before/after); learning curves | X | NB07 §2; report §11.2 |
| ☑ | Many models compared with several methods (10 algorithms, Friedman + Nemenyi, per-fault F1, ROC/PR, McNemar) | X | NB07 §1; report §11.1; app *Model comparison* |
| ☑ | Dashboard of where the model is good and bad | X | app *Strengths & weaknesses*; NB07 §4; report §11.4 |

## Not specified in the university PDFs
Deadline · report format/length · team size · demo format · grading weights. These must be confirmed with the course; none has been assumed.
