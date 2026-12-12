### Test-set findings

1. **The result matches the cross-validation estimate.**
   - On the test set the final model reaches **macro-F1 0.807 [95 % CI 0.755–0.848]**. Accuracy is 0.781, log loss 0.531, Brier score 0.286 and ECE 0.038.
   - CV predicted 0.826 ± 0.020. The test result is 0.019 lower, which is inside the pre-registered ±2 SD band. Every metric of every model falls inside that band.
   - There is no sign of over-fitting to the validation folds. With only 389 rows, the test interval is about ±0.05 wide, so the test set **confirms** the CV estimate rather than refining it.
2. **The ranking on the test set is less decisive than in CV, and we report that as it is.**
   - LightGBM and Random Forest are tied on macro-F1: difference +0.003, paired CI [−0.029, 0.032].
   - LightGBM has clearly better probabilities: log loss −0.058, CI [−0.098, −0.022].
   - Both beat Logistic Regression: +0.059, CI [0.007, 0.118].
   - The selection evidence remains the larger, paired CV comparison: +0.033 with p < 0.001 over 15 folds. The test set was not used to choose.
3. **Per-class results.**
   - Z_Scratch (0.95) and K_Scatch (0.94) are excellent. Stains (0.86) and Dirtiness (0.86) are good, though with only 14 and 11 test rows their intervals are wide (0.67–0.97 and 0.67–1.00).
   - The weak classes are again **Pastry (0.62)**, **Bumps (0.71)** and **Other_Faults (0.72)**, as cross-validation predicted. The Bumps ↔ Other_Faults confusion is the largest error.
4. **The probabilities are reliable on new data.** Top-label ECE is 0.038, and the reliability curve stays close to the diagonal.
5. **Unseen production settings are a caveat.**
   - 24 test rows (6 %) come from settings absent from training. On those rows LightGBM accuracy drops to 0.58, against 0.80 on rows from known settings. Random Forest reaches 0.71 on the same 24 rows.
   - With n = 24 this is anecdotal: 3 rows of difference. But the direction matches grouped CV, where every model loses 0.05–0.07 on unseen settings.
   - **Deployment scope:** reliable for known production settings; for a new line or plate thickness, expect lower accuracy and re-validate.
6. **Confidence-based triage holds up.**
   - At a confidence threshold of 0.6, 79 % of test plates would be classified automatically, at 0.87 accuracy. CV predicted 78 % coverage at 0.88.
   - This was reported, not tuned on the test set.
