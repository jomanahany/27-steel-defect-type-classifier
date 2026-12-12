# Data

| Path | Content |
|---|---|
| `raw/steel_plates_faults.zip` | Official UCI download (id 198), 100,890 bytes, SHA-256 `CB8EB9859198B63F053E443513036B401746FA517EF58BD17C846C6741C93919` |
| `raw/Faults.NNA` | Extracted data: 1,941 rows × 34 whitespace-separated columns, no header |
| `raw/Faults27x7_var` | Extracted column names (27 features + 7 fault flags) |
| `processed/split_indices.csv` | Fixed stratified 80/20 split (seed 42): `row_id → train/test`. **Never regenerate** once models exist |
| `processed/steel_faults_labeled.csv` | Raw features + single `Fault` label + `split` column (no values changed) |
| `sample/sample_batch.csv` | 28 plates (4 per class, drawn from the test rows, **features only, no labels**) + `plate_id`, used as the app's example batch. These rows were already evaluated once in Phase 6; using them as demo input involves no model decisions |

Source: https://archive.ics.uci.edu/dataset/198/steel+plates+faults · Donor: Semeion Research Center (2010) · License: CC BY 4.0.

Raw files are never modified. `src/steel_defects/data.py` extracts the zip if `Faults.NNA` is missing and validates the column names against the documented schema.
