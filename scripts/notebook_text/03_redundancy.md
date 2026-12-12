**Observation.** All four candidates are exact functions of features that stay in the reduced set. The maximum absolute error is ≤ 5.5 × 10⁻⁵, which is the 4-decimal rounding of the published file.
- `TypeOfSteel_A400 = 1 − TypeOfSteel_A300`
- `LogOfAreas = log10(Pixels_Areas)`
- `X_Maximum = X_Minimum + 10^Log_X_Index`
- `Y_Maximum = Y_Minimum + 10^Log_Y_Index`

`Outside_X_Index` is also derived (= X-extent / conveyor length), but it is a *non-linear ratio* of three kept features. A model cannot rebuild a ratio from its parts easily, so it is kept.

**Decision: remove the four copies (feature set `reduced`, 23 features).** The justification is analytical, not tuned on scores:
- **No information is lost**, because each removed value can be recomputed exactly from kept columns.
- **Logistic Regression:** A400 makes the design matrix singular, and the other three inflate coefficient variance (condition number 6.2 × 10⁵ → 65, notebook 02).
- **Trees:** `LogOfAreas` vs `Pixels_Areas` offer identical splits, so keeping both only splits importance between two names.
- **SHAP:** credit for one physical quantity would otherwise be shared between two columns, making explanations harder to read.
- **App:** 4 fewer inputs for the operator to type, and no chance of entering inconsistent pairs (e.g. A300 = A400 = 1).

As the requirements ask, Phase 4 still reports `full` vs `reduced` vs `reduced_eng` cross-validation scores, so the decision is also checked empirically.

**Engineered features (`reduced_eng`, 25 features):**
- `Mean_Luminosity = Sum_of_Luminosity / Pixels_Areas`: brightness independent of size. EDA showed `Sum_of_Luminosity` is ρ = 0.98 with area, so its brightness information is hidden.
- `Luminosity_Range = Max − Min luminosity`: contrast inside the defect.

Both are row-wise formulas with no learned parameters, so they cannot leak.
