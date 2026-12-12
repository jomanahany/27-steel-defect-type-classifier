# Final delivery: SteelVision AI (Project 27)

_Checked on 2026-12-12._

## What was delivered
| Item | Where |
|---|---|
| Redesigned app, six pages | `app/streamlit_app.py`; design and tests in `UI_REDESIGN.md` |
| Live app, open to anyone | https://steelvision-ai.streamlit.app/ |
| Screenshots of the running app | `docs/screenshots/` |
| Demo video, 5 min 29 s, with captions | `reports/demo/Project27_Demo.mp4` |
| Final report, 18 pages | `reports/final_report/FINAL_REPORT.pdf` and `.docx` |
| Notebooks 01–06, executed | `notebooks/` |
| Deployed model | `models/lgbm_temperature.joblib` |
| Submission package | `submission/Project27_Steel_Defect_Classifier.zip` (local only) |

## What did not change
The redesign touched the app, its theme, tests and documents. These stayed the same:
- **Model:** SHA-256 `d983f8ff01f5157d82cc459fc980c0d52531ef1bb42cbc899688c976d3c4da02`, as before the redesign.
- **Results:** after running all notebooks again in a separate copy, all 68 tables, 23 experiment files, 6 model files and 7 data files were byte-identical.
- **Preprocessing and SHAP:** `src/steel_defects/` was not edited.

| Test result of the deployed model (389 plates, used once) | Value |
|---|---|
| Macro-F1 | 0.807 (95 % CI 0.755 to 0.848) |
| Accuracy | 0.781 |
| Log loss | 0.531 |
| Calibration error (ECE) | 0.038 |
| Cross-validated macro-F1 | 0.826 ± 0.020 |

## Verification
| Check | Result |
|---|---|
| Automated tests | 50 of 50 passed (35 existing, 15 new) |
| Browser checks of the running app in Microsoft Edge | 18 of 18 passed: prediction, SHAP for another fault, report download, invalid input, threshold, good and bad CSV files, controls on every page, reduced motion |
| Live app on Streamlit Community Cloud | The same 18 browser checks passed on 2026-12-12, opened without an account |
| Layouts | 1440, 820 and 390 pixels wide: no errors, no sideways scrolling |
| Clean install | New environment with only `app/requirements.txt` and pytest: 38 of 38 app tests passed |
| Notebooks | 6 of 6 executed, 79 of 79 code cells, 0 errors |
| Report | Rebuilt from its source; the key figures were found in the PDF |
| Secrets | No keys, tokens, passwords, e-mail addresses or personal paths found in the project files |

## GitHub
**Uploaded on 2026-12-12** and made public at the owner's request: https://github.com/jomanahany/27-steel-defect-type-classifier

Not included in the repository: the virtual environment, caches, the submission package, two large reference models that a script recreates, and the university's course PDFs.

## Known limits
- Pastry, Bumps and Other_Faults are often confused (test F1 0.62 to 0.72).
- The model is reliable only for production settings it has seen. The app sends other plates to an inspector.
- The app works on measurements that are typed in or uploaded. It does not analyse images or monitor a production line.
- The demo uses a synthetic voice.

## Left for the author
- Fill in the name, ID and supervisor on the report's title page.
- Choose a code licence, if one is wanted.
- The repository is public: anyone can view and download it, only the owner can change it.
