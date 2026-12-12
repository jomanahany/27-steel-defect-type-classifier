**Observations.**
- About 20 % of training rows fall beyond the 1.5×IQR fences for `Sum_of_Luminosity`, `Pixels_Areas` and `Outside_X_Index` (18 % for `X_Perimeter`). The stricter |z| > 3 rule flags only 1–3.5 %.
- Outliers are concentrated by class. **94 % of K_Scatch rows** contain at least one IQR outlier, compared with 0 % of Stains and 17–43 % of the other classes. 23 of the 25 largest defects are K_Scatch.
- The values are physically plausible: all of them passed the consistency rules in notebook 01, such as area fitting inside its bounding box and luminosity staying within 0–255.

**Interpretation and decision.** These "outliers" are the defining signature of a class (large, bright, elongated K_Scatch defects), not measurement errors. Removing or capping them would delete most of one class and bias the model, so **all outliers are kept**. Their influence on the linear model is reduced through a log or power transform in the Phase 3 pipeline rather than through deletion.
