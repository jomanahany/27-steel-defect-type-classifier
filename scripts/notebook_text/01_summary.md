## Summary of data inspection

| Check | Result |
|---|---|
| Shape | 1,941 rows × 34 columns (27 features + 7 one-hot fault flags) |
| Types | 21 integer and 13 float columns, all numeric; no text or category columns to encode |
| Missing values | 0 |
| Exact duplicate rows | 0. There are also 0 rows with identical features, so no conflicting labels |
| Consistency rules (20) | 0 violations: label one-hot, steel type one-hot, ordered bounding boxes and luminosity, positive sizes, luminosity in [0, 255], defect within the conveyor width, `LogOfAreas = log10(Pixels_Areas)`, area within its box, and documented indices in [0, 1] |
| Target | 7 classes, imbalance ratio 12.2 (Dirtiness 55 vs Other_Faults 673) |
| Split | Stratified 80/20 (seed 42): 1,552 train / 389 test, class shares preserved to within 0.6 pp; saved to `data/processed/split_indices.csv` |

**Cleaning decision.** None of the checks found anything to correct, so the raw values are kept unchanged. The only transformation is collapsing the 7 flags into one `Fault` label, saved to `data/processed/steel_faults_labeled.csv`. The structural redundancies (`TypeOfSteel_A400 = 1 − TypeOfSteel_A300`, `LogOfAreas = log10(Pixels_Areas)`) are documented here and handled in Phase 3. Nothing is dropped at the inspection stage.

`Outside_Global_Index` takes only three values {0, 0.5, 1}, so it behaves as an ordinal flag rather than a continuous measurement.
