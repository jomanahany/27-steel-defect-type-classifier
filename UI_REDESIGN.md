# UI redesign: SteelVision AI

The Streamlit app was rebuilt as **SteelVision AI, Intelligent Steel Quality Control and Defect Intelligence Platform**. The redesign changed only the files under `app/`, the Streamlit theme and the tests. The trained model, preprocessing, saved results and SHAP calculation are unchanged (see [What was not changed](#what-was-not-changed)).

![Overview page](docs/screenshots/overview.png)

## Pages
| Page | What it shows | Screenshot |
|---|---|---|
| **Overview** | Identity, animated hero with a real example prediction, key figures, how a decision is made, links to every page, model facts | [overview_full.png](docs/screenshots/overview_full.png) |
| **Prediction studio** | 27 inputs in four groups, example plates, and an inspection report: fault, confidence, runner-up, decision, all probabilities, defect position, SHAP chart, downloadable report | [prediction_studio_full.png](docs/screenshots/prediction_studio_full.png) |
| **Batch queue** | CSV upload, per-row checks, totals, review queue (least confident first), report and explanation for any plate, CSV export | [batch_queue_full.png](docs/screenshots/batch_queue_full.png) |
| **AI insights** | Global and per-fault SHAP importance, heatmap of all faults, measurement value against contribution, two-fault comparison for one plate, how far to trust the explanations | [ai_insights_full.png](docs/screenshots/ai_insights_full.png) |
| **Model performance** | Validation and test scores, model comparison, F1 by fault, confusion matrix, reliability, effect of the review threshold, limitations | [model_performance_full.png](docs/screenshots/model_performance_full.png) |
| **Quality insights** | Fault frequencies, steel type by fault, spread of each measurement, fault signatures. Labelled as historical data, not live production data | [quality_insights_full.png](docs/screenshots/quality_insights_full.png) |

The first two sections of the old app (single plate, batch) kept all their functions. The old *Model and limitations* page became *Model performance*. Overview, AI insights and Quality insights are new.

## Design system
**Colours** (defined once in `app/components/theme.py`)

| Role | Colour |
|---|---|
| Page, panel, raised surface | graphite `#0B0D10`, `#12151A`, `#1A1F26` |
| Primary accent: action, deployed model, predicted fault, push *toward* a fault | orange `#F26A1B` |
| Comparison: other model, production setting, push *away* from a fault | blue `#4E93D2` |
| Everything else | steel grey |

Orange and blue were checked with a colour-vision-deficiency validator on the dark surface. A third grey series failed that check, so no chart uses three series colours. Decisions (*Auto-sort*, *Send to inspector*) always carry an icon and a label, never colour alone.

**Typography.** Headings and figures use Bahnschrift, the DIN-style font that ships with Windows; on other systems a fallback font is used. Text uses Source Sans, which ships with Streamlit. Icons are Material Symbols, also shipped with Streamlit.

**Steel texture.** The brushed-steel surface, the logo and the scratch drawing are small SVGs generated in code. There are no image downloads.

**Motion.** All animation is CSS; there is no JavaScript.

| Where | Motion |
|---|---|
| Hero plate | A scan line crosses the plate, then the defect box and its values appear |
| Hero background | A slow metallic sheen |
| Key figures | Digits roll to their value once |
| Charts and report | A short reveal when they appear |
| Loading | An orange sweep under the spinner |

When the operating system asks for reduced motion, every animation is switched off and the final state is shown at once.

**Layout.** Columns wrap below 1,080 px and stack on phones. Heatmap labels turn upright and legends stack when a chart is narrow.

| Phone, 390 px | Phone, report | Tablet, 820 px |
|---|---|---|
| ![Overview on a phone](docs/screenshots/overview_phone.png) | ![Report on a phone](docs/screenshots/prediction_studio_phone.png) | ![Overview on a tablet](docs/screenshots/overview_tablet.png) |

## Code structure
```
app/
  streamlit_app.py        page setup, sidebar, routing
  assets/style.css        global stylesheet
  components/theme.py     colour tokens, textures, stylesheet loader
  components/ui.py        headers, figure strip, report header, probability bars, position strip, messages
  components/charts.py    all Altair charts
  components/data.py      cached, read-only access to the model, saved results and data
  views/                  home, studio, batch, insights, performance, quality (one render function each)
.streamlit/config.toml    dark theme
```
No package was added: the app still needs only `app/requirements.txt`.

## What was not changed
- **Model:** `models/lgbm_temperature.joblib` has the same SHA-256 as before, `d983f8ff01f5157d82cc459fc980c0d52531ef1bb42cbc899688c976d3c4da02`.
- **Code:** `src/steel_defects/` (preprocessing, validation, prediction, routing, SHAP) was not edited.
- **Results:** every score and chart on the performance and insights pages is read from `reports/tables/` and `reports/experiments/` when the page loads. A few fixed counts are written in the text (389 test plates, 14 Stains and 11 Dirtiness test plates, and the 79 % / 87 % in the threshold help); they match the saved results.

## How it was tested
| Check | Result |
|---|---|
| Existing tests, unchanged | 35 of 35 pass |
| New tests, `tests/test_app_pages.py` | 15 of 15 pass: every page, every Overview button, displayed metrics against the saved tables, report against the model output, invalid input, unseen setting, threshold, chart controls |
| Interaction run in Microsoft Edge | 18 of 18 checks pass: prediction, switching the explained fault, report download, invalid and unseen input, threshold, valid/partly invalid/incomplete/empty CSV uploads, all chart controls, reduced motion |
| Layout at 1440, 820 and 390 px | All six pages: no exception, no browser console error, no sideways scrolling; screenshots inspected |

The screenshots are from the running app and can be retaken with `scripts/capture_screenshots.py`.

## Known limits
- The plate in the hero is a drawing. Its measurements and the prediction under it are real, and the caption says so.
- A dropdown can close if it is opened in the first second after a report appears, while the page is still rendering. Opening it again works.
- On a phone, the 27 inputs are one column and need scrolling.
