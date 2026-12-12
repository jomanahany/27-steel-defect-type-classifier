# Data Quality Report: UCI Steel Plates Faults

Phase 2 · generated from `notebooks/01_Data_Inspection.ipynb` and `02_Exploratory_Data_Analysis.ipynb` (executed 2026-12-11). Every number below comes from the saved tables in `reports/tables/`.

## 1. Provenance
| Item | Value |
|---|---|
| Source | UCI ML Repository, id 198, https://archive.ics.uci.edu/dataset/198/steel+plates+faults |
| Donor | Semeion Research Center, Rome (2010) |
| Download | `steel+plates+faults.zip`, 100,890 bytes, SHA-256 `CB8EB985…C93919`, retrieved 2026-12-11 |
| Files used | `Faults.NNA` (299,482 bytes), `Faults27x7_var` (497 bytes); the names match the documented 34-column schema |
| License | CC BY 4.0 |

## 2. Structure
- **1,941 rows × 34 columns**: 27 numeric features and 7 one-hot fault flags. All columns are numeric (21 int, 13 float).
- Target: one of 7 classes, with exactly one flag per row (verified).

| Class | n | % |
|---|---|---|
| Other_Faults | 673 | 34.7 |
| Bumps | 402 | 20.7 |
| K_Scatch | 391 | 20.1 |
| Z_Scratch | 190 | 9.8 |
| Pastry | 158 | 8.1 |
| Stains | 72 | 3.7 |
| Dirtiness | 55 | 2.8 |

## 3. Quality checks
| Check | Result |
|---|---|
| Missing values | 0 cells |
| Exact duplicate rows | 0 |
| Rows with identical features | 0, so there are no conflicting labels |
| Domain consistency rules | 20 rules, 0 violations (`01_validity_checks.csv`) |
| Identifiers or PII | None |
| Direct target leakage | None found; all features are available at detection time |
| Exact redundancies | `TypeOfSteel_A400 = 1 − A300`; `LogOfAreas = log10(Pixels_Areas)` (difference < 1e-3); `Y_Maximum ≈ Y_Minimum` (ρ = 1.00) |

**Before/after cleaning.** No value was changed and no row was removed, because no check found anything to fix. The only derived artefact is the single `Fault` label plus a `split` column, saved to `data/processed/steel_faults_labeled.csv`.

## 4. Outliers
About 20 % of training rows fall outside the 1.5×IQR fences for area and luminosity (1–3.5 % by |z| > 3). These values are physically valid and concentrated in K_Scatch (94 % of its rows), so they are **kept**. Linear models will get a transform inside the pipeline instead of having outliers removed.

## 5. Risks carried into Phase 3
1. **Rare classes**: in training, only 58 Stains and 44 Dirtiness rows, so per-fold estimates will be noisy.
2. **Multicollinearity**: 17 of 27 features have VIF > 10; after removing 4 structural copies, 8 of 23 still do.
3. **Possible plate or batch clustering** with no ID column: some production settings are 98–100 % one class, and K_Scatch forms tight clusters in PCA. A random split may give optimistic scores, so a group-aware sensitivity check is recommended.
4. **Plant-specific cues**: steel type alone rules out K_Scatch and Stains (A400 only), which may not transfer to other plants.

## 6. Split
Stratified 80/20 with seed 42: 1,552 train and 389 test rows. Saved as indices in `data/processed/split_indices.csv`. The test rows were not used in any EDA.
