**Observations.**
- No column is a row identifier, a personal identifier or a post-outcome field. All 27 inputs are measurements available when a defect is detected, so there is no direct target leakage.
- `Y_Minimum`/`Y_Maximum` take values up to 12,987,661 while a defect's own Y-extent has a median of 21 pixels. These values are positions along the rolled length, not sizes, and 1,939 of 1,941 values are unique.
- The production setting (conveyor length × plate thickness × steel type) forms 239 groups. Some large groups are almost pure: 50 rows at conveyor 1402 / 40 mm / A400 are **all** K_Scatch, and 60 of 61 rows at conveyor 1400 are K_Scatch. Across groups with 10 or more rows, 462 rows (24 %) sit in groups where at least 90 % share one class (`reports/tables/01_production_setting_purity.csv`).

**Interpretation (a risk, not proven).** The dataset has no plate or batch ID, yet several defects very likely come from the same plate or production run. A random split can then place "sibling" defects in both train and test, which would make CV and test scores optimistic. This finding does not change the approved stratified split. For Phase 3 it suggests an additional **group-aware sensitivity check**, with folds grouped by production setting, to measure how much performance depends on having seen the same setting. Position features (`X_*`, `Y_*`) need the same scrutiny in the SHAP analysis.

*(This check used all rows because it describes the data's structure; no learned quantity or modelling choice is fitted on it.)*
