**Observations.** The Kruskal–Wallis test (non-parametric, because of the skew) finds every continuous feature differs across classes (all p < 10⁻¹²). The effect sizes vary widely:
- **Strongest (ε² ≈ 0.40–0.42):** the size and X-extent features `Sum_of_Luminosity`, `Outside_X_Index`, `Log_X_Index`, `Pixels_Areas`/`LogOfAreas`.
- **Moderate (ε² 0.28–0.38):** perimeters, `Edges_Y_Index`, `Steel_Plate_Thickness`, `X_Minimum`, `Orientation_Index`, `Minimum_of_Luminosity`.
- **Weakest (ε² ≈ 0.04):** `Y_Minimum`/`Y_Maximum`, the position along the strip.

Class profiles (training-set medians, `02_class_medians.csv`):
- **K_Scatch:** large (median 6,298 px vs 16–211 for the other classes), dark minimum luminosity (40), strongly X-elongated (`Outside_X_Index` 0.11 vs ≤ 0.01), low `Edges_Y_Index` (0.47), near the left plate edge (median `X_Minimum` 41), thin plates (40 mm), and always steel A400.
- **Stains:** tiny (16 px), bright (minimum luminosity 115.5), saturated-low `SigmoidOfAreas` (0.14), steel A400.
- **Z_Scratch:** mostly A300, near the plate edge (median `X_Minimum` 121).
- **Dirtiness:** thickest plates (median 100 mm), orientation index 0.78.
- **Pastry, Bumps and Other_Faults** have overlapping size and luminosity profiles (`02_top_features_by_class`, `02_scatter_area_vs_luminosity`).

**Interpretation.** K_Scatch and Stains look easy to separate on size, luminosity and steel type. Most of the difficulty will be **Pastry vs Bumps vs Other_Faults** (and Dirtiness, which is rare), where single features overlap heavily and the model must combine shape, position and luminosity cues. Error analysis should check this expectation in Phase 6.
