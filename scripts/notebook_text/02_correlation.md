**Observations.** 32 feature pairs have |Spearman ρ| ≥ 0.8. They form clear blocks:
- **Exact or structural copies:** `TypeOfSteel_A300` and `A400` (ρ = −1), `Pixels_Areas` and `LogOfAreas` (ρ = 1, a monotone transform), `Y_Minimum` and `Y_Maximum` (ρ = 1.00), `X_Minimum` and `X_Maximum` (0.95).
- **Size block:** `Pixels_Areas`, `Sum_of_Luminosity`, `X/Y_Perimeter`, `LogOfAreas`, `SigmoidOfAreas` and `Log_Y_Index` are mutually correlated at ρ 0.89–0.98. `Sum_of_Luminosity` is essentially area × mean brightness.
- **X-extent block:** `Outside_X_Index` and `Log_X_Index` (0.99), both related to `X_Perimeter` (0.89) and inversely to `Edges_Y_Index` (−0.81).
- Others: `Orientation_Index`–`Outside_Global_Index` (0.87) and `Maximum_of_Luminosity`–`Luminosity_Index` (0.85).

**Interpretation.** Many of the 27 measurements describe a few underlying properties: defect size, X-elongation, position, brightness and shape. Tree models tolerate this. For Logistic Regression it inflates coefficient variance, and for SHAP it splits credit between correlated features. Explanations should therefore be read at the level of these blocks, not individual columns.
