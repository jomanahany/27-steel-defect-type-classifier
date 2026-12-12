### Recommended final model: tuned LightGBM with temperature scaling

**Configuration**
- Features: the `reduced` set (23 features).
- `class_weight="balanced"`.
- Trees: `num_leaves=16`, `max_depth=8`, `n_estimators=200`, `min_child_samples=5`.
- Learning and sampling: `learning_rate=0.03`, `colsample_bytree=0.5`, `subsample=1.0`, `reg_lambda=0`.
- The model is wrapped in `CalibratedClassifierCV(method="temperature", cv=5)`.

**Why this model**
1. **It beats Random Forest, and the gap is now statistically reliable.**
   - On the same 15 paired splits, with both models tuned and calibrated, macro-F1 is 0.826 vs 0.793: a difference of +0.033 with p < 0.001 (corrected t-test). In Phase 4 the gap was 0.026 with p = 0.07.
   - Log loss is also better: 0.515 vs 0.588 (p < 0.001).
   - It fits about 5× faster.
2. **It is the most robust model.**
   - Under grouped CV, which tests on production settings the model has not seen, tuned LightGBM scores 0.773. That is 0.017 above its default.
   - It also loses the least when moving from stratified to grouped CV (0.052).
   - Its Dirtiness F1 under grouped CV rises from 0.76 to 0.80.
3. **It is the simplest configuration on the validation plateau.** This follows from the one-standard-error rule and the complexity curves. Going down to 8 leaves or 100 rounds costs a measurable 0.015.
4. **Its probabilities are usable.**
   - Log loss is 0.515, Brier score 0.277 and top-label calibration error (ECE) 0.045.
   - The default baseline had 0.700, 0.318 and 0.123.
   - This is what makes confidence-based triage possible.
5. **The simpler alternative is not "almost as good".**
   - Logistic Regression is about 0.10 lower in macro-F1 (0.72), and lower on every class.
   - It stays as the **interpretable benchmark** for the SHAP comparison in Phase 6, not as the final model.

**What we do *not* claim**
- That tuning improved macro-F1. The gain is +0.007 and not significant; the benefit of tuning is better probabilities and robustness under grouped CV.
- That calibration on top of tuning significantly improved LightGBM. Every metric moves in the right direction, but by small amounts. It is kept because it costs a single parameter and the pre-registered rule selects it.
- That Pastry, Bumps and Other_Faults can be separated much better with these features. The evidence points to genuine overlap between the classes.

**Next step (Phase 6, after approval)**
- Fit the selected pipeline once on all 1,552 training rows.
- Evaluate it **once** on the 389 untouched test rows.
- Report the test metrics with bootstrap confidence intervals next to these CV estimates.
- Then run the SHAP analysis.
