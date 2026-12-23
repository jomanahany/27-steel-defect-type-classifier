# SteelVision AI: Steel Defect Type Classifier

**An explainable steel-defect classification system built with LightGBM, SHAP and Streamlit.**

SteelVision AI classifies each surface defect on a steel plate into one of **7 fault types** from **27 inspection measurements**, using the UCI *Steel Plates Faults* data (1,941 plates). Its probabilities are calibrated, every prediction is explained with SHAP, and uncertain plates go to a human inspector.

**Open the live app:** https://steelvision-ai.streamlit.app/ (no account needed; the first visit after a quiet period can take a minute while it wakes up)

![SteelVision AI overview](docs/screenshots/overview.png)

University Machine Learning project · Project 27 · complete and audited (see [FINAL_AUDIT.md](FINAL_AUDIT.md)).

The app works on measurements that you supply. It does not look at images, and it is not connected to a production line.

## Results
| Model (tuned, temperature-scaled) | CV macro-F1 (training) | **Test macro-F1** [95 % CI] | Test accuracy | Test log loss |
|---|---|---|---|---|
| **LightGBM (deployed)** | **0.826 ± 0.020** | **0.807** [0.755, 0.848] | **0.781** | **0.531** |
| Random Forest | 0.793 ± 0.022 | 0.804 [0.755, 0.845] | 0.774 | 0.588 |
| Logistic Regression | 0.722 ± 0.027 | 0.748 [0.688, 0.793] | 0.730 | 0.719 |
| Dummy (stratified) | 0.136 | – | – | – |

- **Test set.** It has 389 plates and was used once, after the model had been selected on cross-validation.
- **Calibration.** On the test set the calibration error (ECE) is 0.038.
- **Strong classes:** Z_Scratch, K_Scatch, Stains and Dirtiness (F1 ≥ 0.86).
- **Weak classes:** Pastry, Bumps and Other_Faults (F1 0.62–0.72), which overlap in feature space.
- **Production settings.** SHAP shows that conveyor length, plate thickness and steel type carry 27 % of the attribution. The model is therefore valid for production settings it has seen, and the app sends plates from unseen settings to an inspector.

## Application
| Prediction studio | Batch queue |
|---|---|
| ![Prediction studio](docs/screenshots/prediction_studio.png) | ![Batch queue](docs/screenshots/batch_queue.png) |
| **AI insights** | **Model performance** |
| ![AI insights](docs/screenshots/ai_insights.png) | ![Model performance](docs/screenshots/model_performance.png) |

**Pages**
- **Overview:** what the system does, its key figures, and links to every page.
- **Prediction studio:** enter or pick a plate and get an inspection report with the predicted fault, calibrated probabilities, the runner-up, a SHAP explanation for any fault, and a downloadable file.
- **Batch queue:** upload a CSV to have every row checked and classified. Each plate is auto-sorted or sent to the inspector, least confident first, and results can be downloaded. An example file is in `data/sample/sample_batch.csv`.
- **AI insights:** global, per-fault and per-plate SHAP explanations.
- **Model performance:** saved test results with confidence intervals, confusion matrix, calibration, and where the model should not be trusted.
- **Model comparison:** ten algorithms on identical folds, Friedman and Nemenyi ranking, one split against cross-validation, F1 by fault and model, and what the model relies on (ablation and permutation importance).
- **Strengths & weaknesses:** accuracy by group of plates (confidence, how common the production setting is, defect size, thickness, position, steel type, conveyor length, brightness), recall by fault and thickness, and the most common mistakes.
- **Quality insights:** patterns in the historical data set.

The design, its components and how it was tested are described in [UI_REDESIGN.md](UI_REDESIGN.md).

**Demo video** (5 min 29 s, captions): [reports/demo/Project27_Demo.mp4](reports/demo/Project27_Demo.mp4)

## Extended analysis (beyond the requirements)
Notebook 07 and `scripts/run_extras.py` add the following, without changing the deployed model:
- **Ten models compared** on the same 15 folds. LightGBM ranks first (macro-F1 0.826). Friedman p < 0.001, Nemenyi critical difference 3.9 ranks. McNemar on the test predictions: LightGBM vs Random Forest p = 0.73.
- **Cross-validation before and after.** Thirty single 80/20 splits put LightGBM anywhere from 0.78 to 0.87; the 5 × 3 cross-validation mean has a standard error of about 0.005. Learning curves are still rising, so more data would help.
- **More explainable AI.** Feature-group ablation, permutation importance (Spearman 0.81 with SHAP), a surrogate decision tree (76 % fidelity at depth 6) and a t-SNE map of the SHAP explanations.
- **Where the model is strong and weak.** Accuracy by confidence, setting frequency, size, thickness, position, steel type, conveyor length and brightness, in cross-validation and on the test set.

| Model comparison | Strengths & weaknesses |
|---|---|
| ![Model comparison](docs/screenshots/model-comparison.png) | ![Strengths and weaknesses](docs/screenshots/strengths-weaknesses.png) |

![Where the model is strong and weak](reports/figures/07_slices.png)

Rebuild: `.venv\Scripts\python scripts\run_extras.py` (about 5 minutes), then `.venv\Scripts\python scripts\build_notebook_07.py`.

## Architecture
```mermaid
flowchart LR
  A["27 measurements<br/>form or CSV"] --> B["Validation<br/>schema, ranges, consistency"]
  B -->|valid rows| C["Preprocessing<br/>23 features kept"]
  B -->|invalid rows| X["Rejected with a reason"]
  C --> D["5 LightGBM models<br/>each temperature-scaled"]
  D --> E["Averaged, calibrated<br/>probabilities"]
  E --> F{"Confidence at or above threshold<br/>and known production setting?"}
  F -->|yes| G["Auto-sort"]
  F -->|no| H["Inspector"]
  D --> S["TreeSHAP explanation"]
```
The app, notebooks and tests all use the same package, `src/steel_defects/`. The app only loads the saved model; it never retrains it.

## SHAP explanations
| Most important measurements | By fault type |
|---|---|
| ![Global SHAP importance](reports/figures/06_shap_global.png) | ![SHAP importance per fault](reports/figures/06_shap_per_class.png) |

SHAP describes the model, not physical causes.

## Deliverables
| | |
|---|---|
| Final report | [reports/final_report/FINAL_REPORT.pdf](reports/final_report/FINAL_REPORT.pdf) · [.docx](reports/final_report/FINAL_REPORT.docx) · [.md source](reports/final_report/FINAL_REPORT.md) |
| Demo video (5 min 29 s, captions) | [reports/demo/Project27_Demo.mp4](reports/demo/Project27_Demo.mp4) · how it was made: [reports/demo/README.md](reports/demo/README.md) |
| **Final project notebook** (executed; the whole project in one file, from the raw data to the final model, SHAP and the extended analysis) | [notebooks/Final_Project_Notebook.ipynb](notebooks/Final_Project_Notebook.ipynb) · its figures and tables: [reports/final_notebook/](reports/final_notebook/) |
| Notebooks 01–07, one per phase (executed; 07 is the extended analysis) | [notebooks/](notebooks/) |
| Trained pipeline | [models/lgbm_temperature.joblib](models/) + [model_card.json](models/model_card.json) |
| App | [app/streamlit_app.py](app/streamlit_app.py) · design: [UI_REDESIGN.md](UI_REDESIGN.md) |
| Delivery summary · audit · decisions · experiment log · requirements | [FINAL_DELIVERY.md](FINAL_DELIVERY.md) · [FINAL_AUDIT.md](FINAL_AUDIT.md) · [DECISIONS.md](DECISIONS.md) · [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) · [REQUIREMENTS_CHECKLIST.md](REQUIREMENTS_CHECKLIST.md) |

## Quick start (Windows PowerShell)
Requires Python 3.14. The project was developed and tested with 3.14.4.
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\streamlit run app\streamlit_app.py
```
The app opens at http://localhost:8501. On macOS or Linux, use `.venv/bin/` instead of `.venv\Scripts\`.

Online deployment (GitHub and Streamlit Community Cloud) is described step by step in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Tests
```powershell
.venv\Scripts\python -m pytest -q
```
To check the whole project at once (files, model, packages, notebooks, links, secrets and tests), run `.venv\Scripts\python scripts\check_project.py`.

There are 51 tests:
- **Metrics:** checked against scikit-learn.
- **Data handling:** split integrity, and preprocessing that learns only from training folds.
- **Model integrity:** the saved model reproduces the reported test predictions exactly.
- **Input validation:** every rule the app applies.
- **Routing:** threshold and unseen-setting rules.
- **App pages:** all six pages, run end to end with Streamlit `AppTest`, including a check that the displayed metrics equal the saved results.

## Reproduce the analysis
```powershell
.venv\Scripts\python scripts\build_notebooks.py
```
This rebuilds and executes notebooks 01–06 and regenerates every figure and table. The heavy computations are cached in `reports/experiments/`:
- `scripts/run_phase5.py`: tuning, re-scoring, calibration and grouped CV (about 10 minutes from scratch).
- `scripts/run_phase6.py`: final fit, the single test evaluation, bootstrap and SHAP. The test stage refuses to run a second time.

**Dependencies.** `requirements.txt` pins everything for the analysis and the app, `app/requirements.txt` only what the app needs, and `requirements-dev.txt` the report and video tools. Main packages: scikit-learn 1.10.0, LightGBM 4.7.0, shap 0.54.1, Streamlit 1.68.0.

On a fresh clone, run `scripts\run_phase6.py fit` once to recreate the two reference models, which are not versioned because of their size.

The deliverables are rebuilt with extra tools (`pip install -r requirements-dev.txt`):
- `scripts/build_report.py`: makes the DOCX and the PDF (via Microsoft Word).
- `scripts/make_demo_video.py`: records the demo from the running app (Windows and Microsoft Edge).
- `scripts/capture_screenshots.py`: retakes the screenshots from the running app.
- `scripts/build_submission.py`: makes the submission folder and zip.

## Project structure
```
app/                 streamlit_app.py, views/ (pages), components/ (design system, charts, data), assets/style.css,
                     requirements.txt (app-only, for Streamlit Cloud)
data/                raw/ (UCI files, untouched), processed/ (fixed split), sample/ (example batch)
docs/                METHODOLOGY.md, DEPLOYMENT.md, DEMO.md, screenshots/
models/              lgbm_temperature.joblib (deployed), model_card.json, known_settings.json, feature_ranges.csv
notebooks/           Final_Project_Notebook (the whole project in one file) ·
                     01 Data inspection · 02 EDA · 03 Preprocessing & validation · 04 Baselines ·
                     05 Optimisation & calibration · 06 Final evaluation & explainability · 07 Extended analysis
reports/             final_report/, final_notebook/ (figures and tables of the final notebook), demo/, figures/, tables/, experiments/ (cached results)
scripts/             build_notebooks.py, run_phase5.py, run_phase6.py, build_report.py, make_demo_video.py,
                     capture_screenshots.py, build_submission.py, check_project.py, run_extras.py, build_notebook_07.py
src/steel_defects/   config, data, eda, plotting, features, validation, models, evaluation, tuning, inference
tests/               test_evaluation.py, test_app.py, test_app_pages.py
```

## Method in brief
- **Split.** A fixed stratified 80/20 split (seed 42). All model development used the 1,552 training plates only.
- **Models and validation.**
  - Three learners were compared on identical repeated stratified 5×3 folds, with corrected paired t-tests.
  - Grouped CV by production setting tests robustness.
- **Tuning and calibration.**
  - Small searches focused on regularisation, re-scored on fresh folds, with a one-standard-error rule.
  - Temperature scaling was chosen among four calibration methods by a pre-registered rule.
- **Explanations.** TreeSHAP on each calibrated sub-model; faithfulness was checked against the deployed probabilities.

Every decision is recorded in `DECISIONS.md`; the full write-up is in the final report.

## Data and licence
- **Data.** UCI Machine Learning Repository, dataset 198, *Steel Plates Faults* (Semeion Research Center, 2010), licensed CC BY 4.0: https://archive.ics.uci.edu/dataset/198/steel+plates+faults. The raw files are kept unchanged in `data/raw/`.
- **Code licence.** None has been chosen yet; that is the author's decision.
