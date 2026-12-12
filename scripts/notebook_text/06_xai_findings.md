### Explainability findings

**The explanation is faithful to the deployed model.**
- The 5 sub-models' tempered logits can be averaged and passed through softmax. That reproduces the calibrated output's predicted class for 99.5 % of test rows, with a mean absolute probability difference of 0.003.
- SHAP additivity is exact.
- The global ranking of features is the same on training and test rows (Spearman ρ = 0.995), so the explanations are stable.

**What the model uses (global and per-class)**
- **Pastry:** edge shape (`Edges_Y_Index`), orientation and minimum luminosity. Pastry defects are elongated along Y, darker spots.
- **K_Scatch:** plate thickness and X-extent (`Outside_X_Index`, `Log_X_Index`). These are wide defects, found only on A400 steel (see EDA).
- **Stains:** defect size (`Pixels_Areas`) and total luminosity. These are small, bright regions.
- **Dirtiness:** squareness (`Square_Index`) and position on the plate (`X_Minimum`, `Y_Minimum`).
- **Bumps and Other_Faults:** minimum luminosity, steel type and plate thickness. No single shape feature separates these two classes, which is consistent with their overlap (Phase 5 kNN analysis).
- The directions are physically interpretable. For example, high `Edges_Y_Index` and high `Orientation_Index` push toward Pastry, and very dark minima push away from it.

**Important caveat: the model partly relies on production context.**
- Three variables describe the production setting rather than the defect itself: conveyor length, plate thickness and steel type. They are 13 % of the inputs but carry **27 % of all SHAP attribution**.
- The share is highest for Z_Scratch (54 %), K_Scatch (32 %) and Other_Faults (24 %).
- Part of this is genuine domain signal. Some fault types occur only on certain steels or lines, and Z_Scratch still scores 0.88 under grouped CV.
- Part of it is a shortcut that will not transfer to new settings. That explains the 0.05–0.07 grouped-CV drop and the weak result on the 24 unseen-setting test rows.
- Removing these variables would discard real information for known settings. The right response is to **document the scope** and monitor accuracy when a new setting appears.
- `X_Minimum` and `Y_Minimum` (position on the plate) also matter for Dirtiness. That could reflect where dirt accumulates, or it could be specific to how this dataset was collected. It cannot be verified without plate identifiers.

**Comparison with the interpretable reference (L1 Logistic Regression)**
- The two models agree well on Pastry (ρ = 0.69) and Dirtiness (0.55), and moderately on Z_Scratch (0.44). They largely agree on the top features for those classes.
- They disagree on K_Scatch, Stains, Bumps and Other_Faults (ρ between −0.34 and 0.20).
- This is expected rather than alarming, for three reasons:
  1. Many features are strongly correlated (32 pairs with |ρ| ≥ 0.8 in the EDA), so either model can lean on a different member of a correlated group.
  2. Logistic Regression sees log-transformed, linear effects, while the trees capture thresholds and interactions.
  3. Logistic Regression is 0.06 macro-F1 worse precisely on those classes.
- Agreement between the two models is evidence of robust signal for Pastry, Dirtiness and Z_Scratch. For the other classes, feature-level explanations should be read as "this group of correlated features", not as single causal drivers.

**Local explanations**
The three cases are chosen by rule.
- **Correct Dirtiness case:** driven by edge, squareness and position features.
- **Correct Pastry case:** driven by orientation and Y-edge shape.
- **Confident Bumps → Other_Faults error:** driven mostly by plate thickness, a setting variable. This is a concrete example of the shortcut risk above, and it is a good case to show in the app.
