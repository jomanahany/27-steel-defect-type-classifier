### What re-scoring and calibration show

**1. Tuning does not significantly improve macro-F1, but it improves the probabilities a lot.** All figures are on fresh seed-2026 splits, paired with the default settings.

| | Δ macro-F1 | p | Δ log loss | p |
|---|---|---|---|---|
| LightGBM | +0.007 | 0.45 | **−0.178** (0.700 → 0.522) | < 0.001 |
| Random Forest | +0.003 | 0.66 | −0.094 | 0.057 |
| Logistic Regression | −0.003 | 0.69 | −0.001 | 0.73 |

- LightGBM improves in 10 of 15 folds and 2 of 3 repeats. The gain is consistent but small, so **we do not claim a macro-F1 improvement.**
- We do claim a large, significant gain in log loss, and in Brier score (0.318 → 0.280).
- This answers the Phase 4 concern of log loss 0.71 despite AUC 0.96. The cause was mostly over-confident leaves from the default learning rate of 0.1. That is a **regularisation** problem, so tuning fixed it, not calibration.

**2. Calibration after training adds a little for LightGBM and helps Random Forest.**

- **Temperature scaling** is the only method that lowers log loss for all three models.
- **Isotonic** gives the best expected calibration error (ECE), but the *worst* log loss (LightGBM 0.63, Random Forest 0.73) and the largest spread across folds. With about 1,000 rows split over 7 one-vs-rest fits, its step function over-fits and produces near-zero probabilities, which log loss punishes heavily.
- **Sigmoid** (one-vs-rest Platt scaling) never helps, and it costs Random Forest 0.010 macro-F1.
- **LightGBM** with temperature scaling:
  - log loss 0.522 → 0.515
  - ECE 0.055 → 0.045
  - Brier 0.280 → 0.277
  - macro-F1 +0.002

  Every metric moves in the right direction, but none of these changes is significant (p ≥ 0.29).
- **Random Forest** with temperature scaling: log loss −0.047 (p = 0.04) and ECE 0.093 → 0.046 (p < 0.001). Its averaged votes are under-confident, and temperature scaling sharpens them.

**The reliability diagrams show the same pattern more clearly.** Their legend ECE is computed on all 4,656 pooled out-of-fold predictions. The per-fold means in the tables are higher, because 10 bins on about 310 rows are noisy.
- Uncalibrated tuned LightGBM sits **below** the diagonal, so it is over-confident. Temperature scaling moves it onto the line: pooled ECE 0.044 → 0.017.
- Random Forest sits **above** the diagonal, so it is under-confident. Temperature scaling corrects it: 0.084 → 0.021.
- Below a confidence of about 0.4, every bin holds only a handful of rows, so those points should not be read.

**The pre-registered rule** picks the method with the lowest log loss that does not significantly lower macro-F1. That is **temperature scaling for every model**. It has a single parameter, so it cannot over-fit the way isotonic does, and it does not change the order of class probabilities within a row.

**Caveat:** `CalibratedClassifierCV(ensemble=True)` averages 5 inner models, each trained on 80 % of the training rows. So a small part of the "calibrated" difference comes from ensembling, not from calibration alone.
