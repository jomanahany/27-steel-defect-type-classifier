**PCA observation.** 9 principal components explain 90 % of the variance of the 25 continuous features (11 explain 95 %). In the first two components K_Scatch forms its own region (PC1 > 2.5), and Stains forms a small group at low PC1/PC2. The remaining classes overlap (figure `02_pca_scatter`). K_Scatch appears as several tight, separate clusters rather than one cloud. That pattern fits finding F7: groups of near-identical defects, probably from the same plate or run.

## Evidence-based EDA findings

| # | Finding (observation) | Evidence | Implication for Phase 3 |
|---|---|---|---|
| F1 | Data is complete and internally consistent: 0 missing, 0 duplicates, 0 violations across 20 domain rules | `01_schema.csv`, `01_validity_checks.csv` | No imputation or row removal needed; keep the input-validation rules for the app |
| F2 | Imbalance ratio 12.2; Stains 72 and Dirtiness 55 rows (58 and 44 in train) | `01_class_distribution.csv` | Macro-F1, class weights first, per-class CV spread; SMOTE only inside folds |
| F3 | Heavy right skew in size and luminosity totals (skew up to 5.3) | `02_descriptive_stats.csv`, histograms | Power or log transform inside the LR pipeline; none for trees |
| F4 | IQR "outliers" are a class signature (94 % of K_Scatch rows, 0 % of Stains) and physically valid | `02_outliers_by_class.csv` | Keep all outliers; no capping or removal |
| F5 | Strong redundancy: 32 pairs with \|ρ\| ≥ 0.8; 4 structural copies; condition number 6.2 × 10⁵ → 65 once they are removed | `02_high_corr_pairs.csv`, `02_vif_comparison.csv` | Drop structural copies for LR (test with CV); interpret SHAP by feature block |
| F6 | Size and X-extent features separate the classes most (ε² ≈ 0.4); Y-position the least (0.04) | `02_class_separation_kruskal.csv` | Expect these to dominate importance; treat a large Y-position importance as a warning sign |
| F7 | Steel type and production setting are strongly class-linked (K_Scatch and Stains only on A400; some setting groups 98–100 % one class) | `02_steel_type_by_class.csv`, `01_production_setting_purity.csv` | Possible plate or batch clustering: add a group-aware CV sensitivity check |
| F8 | Pastry, Bumps and Other_Faults overlap on single features | class boxplots, PCA | The main expected confusion; focus error analysis here |

**Limitations.** The dataset comes from one plant and has no plate, batch or time ID. The feature definitions (e.g. `Empty_Index`, `Luminosity_Index`) are only briefly documented by the donor, and 1,941 rows is small for the rare classes.
