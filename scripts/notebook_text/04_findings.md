## Findings (all numbers from the cells above; primary CV = 15 stratified folds on 1,552 training rows)

**1. Model ranking.**

| Model (best default config) | Macro-F1 (mean ± SD) | Accuracy | Macro OvR AUC | Log loss |
|---|---|---|---|---|
| LightGBM | **0.820 ± 0.024** | 0.794 | 0.963 | 0.714 |
| Random Forest | 0.794 ± 0.029 | 0.765 | 0.957 | 0.708 |
| Logistic Regression | 0.719 ± 0.035 | 0.713 | 0.929 | 0.769 |
| Dummy (stratified) | 0.136 | 0.227 | 0.495 | — |

All three models are far above both Dummy references and clearly above the setting-lookup probe (0.667).
- LightGBM vs Logistic Regression and Random Forest vs Logistic Regression are significant (corrected paired t-test, p ≤ 0.0001).
- **LightGBM vs Random Forest is not significant (+0.026, p = 0.071).** With 1,552 rows the evidence favours LightGBM but does not rule out RF, so both go to Phase 5.

**2. Feature sets make no measurable difference.** None of the 18 feature-set comparisons is significant: all |Δ| ≤ 0.007 and p ≥ 0.24. Removing the four exact copies costs nothing, and the two engineered luminosity features add nothing. Following the parsimony rule fixed in Phase 3, **`reduced` (23 features) is adopted for all models**. The apparent LightGBM "best" (`reduced_eng`, 0.820 vs 0.818 for `reduced`) is within repeat-to-repeat noise.

**3. Class weighting depends on the model.**
- *Logistic Regression:* `balanced` is significantly **worse** (−0.055, p ≤ 0.017 for every feature set). Investigation shows that with 12× weight on Dirtiness, the linear model predicts Dirtiness for about 115 rows per repeat instead of 36. 48 of those are Other_Faults, so Dirtiness precision falls to 0.30 and Other_Faults recall collapses. A linear boundary cannot absorb that much re-weighting. **Keep LR unweighted.**
- *Random Forest and LightGBM:* `balanced` is slightly better on macro-F1 (+0.005 to +0.011, not significant). It consistently raises **Dirtiness recall** (LightGBM 0.72 → 0.79; RF 0.72 → 0.80) at a small precision cost. **Keep `balanced`**, because missing a rare defect type is the costlier error in quality control.

**4. Rare classes are *not* the main weakness.**

| Class | Support / repeat | Precision | Recall | F1 |
|---|---|---|---|---|
| Stains | 58 | 0.943 | 0.948 | 0.945 |
| Dirtiness | 44 | 0.892 | 0.788 | 0.836 ± 0.040 |
| Pastry | 126 | 0.669 | 0.635 | **0.651** |
| Bumps | 321 | 0.642 | 0.694 | **0.667** |
| Other_Faults | 538 | 0.746 | 0.731 | 0.738 |

(Figures are for LightGBM, `reduced`, `balanced`.) Stains is distinctive (tiny and bright, EDA F6). Dirtiness is reasonably good but has the largest variance across repeats, because it has only 44 rows. The real difficulty is the **Pastry, Bumps and Other_Faults cluster**: about 101 Other_Faults rows per repeat are predicted as Bumps. This matches EDA F8, where these classes overlap on every single feature. `Other_Faults` is a catch-all label, so part of this confusion may be irreducible label heterogeneity rather than model weakness.

**5. Stability.**
- Repeat-to-repeat ranges of the per-repeat mean are 0.005–0.029.
- The top configuration changes between repeats, though it is always a LightGBM `balanced` variant.
- Conclusion: differences below about 0.01 between configurations are noise. Only model family and LR weighting are robust effects.

**6. Grouped robustness check.** On production settings never seen in training, macro-F1 drops by only **0.05–0.06** (LightGBM 0.821 → 0.760; RF 0.794 → 0.747; LR 0.721 → 0.665), and the ranking is unchanged. By contrast, the setting-lookup probe falls from 0.67 to 0.07. So the models rely mainly on defect geometry and luminosity, not on recognising the setting.
- *Limitation:* the setting is a coarse proxy, not a plate ID. This shows robustness to **unseen settings**, not proof of plate-level generalisation.
- In grouped CV, RF is better than LightGBM on Dirtiness (0.79 vs 0.74), which supports keeping RF as a candidate.

**7. Model complexity.**
- Default LightGBM builds about 21,000 leaves (100 rounds × 7 classes × up to 31 leaves) on about 1,240 rows.
- Default RF grows about 34,000–44,000 nodes.
- Both are heavily over-parameterised for this data size, so regularisation is the main tuning lever.

## Recommendation for Phase 5
| Candidate | Config | Role | Tuning focus |
|---|---|---|---|
| **LightGBM** | `reduced`, `balanced` | primary candidate | num_leaves, min_child_samples, learning_rate × n_estimators, feature/bagging fractions, L2 (λ) |
| **Random Forest** | `reduced`, `balanced` (also `balanced_subsample`) | close competitor (p = 0.07), strong on Dirtiness in grouped CV | max_features, min_samples_leaf, max_depth, n_estimators |
| Logistic Regression | `reduced`, unweighted | interpretable reference | C (L2 strength) only |

**SMOTE is not warranted.** The pre-registered trigger was rare-class F1 < 0.70, and it is not met (Stains 0.95, Dirtiness 0.84). Phase 5 should instead target the Pastry/Bumps/Other_Faults confusion and probability calibration, since log loss is 0.71 despite AUC 0.96.
