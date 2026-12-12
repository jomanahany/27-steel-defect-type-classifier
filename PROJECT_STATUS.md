# Project Status

_Last updated: 2026-12-12 (SteelVision AI redesign)_

| Phase | Status |
|---|---|
| 1 Requirements and roadmap | ✅ Approved |
| 2 Data inspection and EDA | ✅ Approved |
| 3 Methodology and architecture | ✅ Approved |
| 4 Baseline models | ✅ Approved |
| 5 Optimization and calibration | ✅ Approved |
| 6 Final evaluation and SHAP | ✅ Approved (the user approved all remaining phases) |
| 7 Streamlit app | ✅ Complete |
| SteelVision AI interface redesign | ✅ Complete and tested (`UI_REDESIGN.md`) |
| Final documentation and report | ✅ Complete |
| Independent final audit | ✅ Approved by the user (`FINAL_AUDIT.md`) |
| Submission package | ✅ Built (`submission/`), see below |
| GitHub / Streamlit Cloud | ⏳ Prepared; publishing waits for the user (waits for approval to install Git) |

## Progress record (for resuming after an interruption)
**Last completed step (2026-12-12):** redesign, demo video, report, package and final checks are done.
**Next step:** upload to a private GitHub repository. It waits for the owner's approval to install Git and GitHub CLI.

To resume:
1. Run `.venv\Scripts\python scripts\check_project.py`. It checks the files, model, packages, notebooks, links, secrets and tests in about a minute.
2. If it passes, nothing was damaged. Continue with the next step above.
3. Long computations do not start over: their results are cached in `reports/experiments/`, and the notebooks read them.

**Which copy is the original:** this folder, on the computer named JC. A second version was rebuilt from the documents on another computer (DESKTOP-794515C) while this one was asleep. It has the same test results, but its code and model file are different (model SHA-256 `c55aed55…` there, `d983f8ff…` here). Do not copy files between the two.

## Final model and results (unchanged since Phase 6)
**Model:** tuned LightGBM with temperature scaling, saved as `models/lgbm_temperature.joblib` (sha256 `d983f8ff01…`).

**Test set (used once, 389 plates):**
- Macro-F1 **0.807** [95 % CI 0.755, 0.848].
- Accuracy 0.781.
- Log loss 0.531.
- ECE 0.038.

**Cross-validation:** macro-F1 0.826 ± 0.020, consistent with the test result.

**Per-class strength:**
- Strong: Z_Scratch, K_Scatch, Stains and Dirtiness (F1 ≥ 0.86).
- Weak: Pastry, Bumps and Other_Faults (F1 0.62–0.72).

## Deliverables
| Deliverable | Location |
|---|---|
| Final report | `reports/final_report/FINAL_REPORT.pdf` (18 pages), `FINAL_REPORT.docx` (editable), `FINAL_REPORT.md` (source) |
| Demo video | `reports/demo/Project27_Demo.mp4` (5 min 29 s, 1080p, captions burned in + `.srt`) |
| Notebooks | `notebooks/01–06`, all executed with 0 errors |
| App | `app/streamlit_app.py`; guide in `docs/DEPLOYMENT.md` |
| Tests | 50 tests, all passing (`python -m pytest -q`) |
| Documentation | `README.md`, `docs/METHODOLOGY.md`, `DECISIONS.md` (D1–D50), `EXPERIMENT_LOG.md` (E0–E17), `REQUIREMENTS_CHECKLIST.md`, `FINAL_AUDIT.md`, `UI_REDESIGN.md`, `FINAL_DELIVERY.md` |
| Submission package | `submission/Project27_Steel_Defect_Classifier/` and `.zip`, with `SUBMISSION_CONTENTS.md` |

## Open points (need the user)
- **Title page:** the report has placeholders for student name, ID and supervisor. Fill them in the DOCX, then save as PDF from Word (or rerun `scripts/build_report.py` after editing `FINAL_REPORT.md`).
- **Demo voice:** the video uses a synthetic Windows voice. If the course expects your own voice, record over it using `reports/demo/assets/narration.json` as the script.
- **GitHub:** install Git and push to a private repository (`docs/DEPLOYMENT.md` §3). Not done: it needs a system-wide install and your account.
- **Streamlit Cloud:** deploy from that repository (`docs/DEPLOYMENT.md` §4). Not done: it needs your account and publishes the app.
- **Licence** for the code: your choice.

## Final verification (2026-12-12)
- All 6 notebooks rebuilt and executed in a separate copy: 79 of 79 code cells, 0 errors, and every result table unchanged.
- `pytest`: 50 passed.
- Clean virtual environment with only `app/requirements.txt`: 38 app tests passed.
- The deployed model reproduces the reported test predictions exactly (test in `tests/test_app.py`).
- Report numbers cross-checked against `reports/experiments/` and `reports/tables/`.
