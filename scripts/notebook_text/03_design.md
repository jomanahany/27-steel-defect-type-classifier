**Observations (preprocessing checks).**
- log10 cuts the skew of the 8 heavy-tailed features from 2.2–5.3 to |skew| ≤ 1.0.
- Every preprocessor fitted on one training fold returns finite values, with the expected column counts: 27 (`full`), 23 (`reduced`) or 25 (`reduced_eng`).
- For the linear pipeline, scaled training-fold means are ~0 while validation-fold means are not (up to 0.14). This shows the scaler learns only from the training fold.
- Tree pipelines pass values through unchanged.
- All three model pipelines can be pickled, so the exact validated object can be saved and loaded by the Streamlit app.

## Pipeline architecture (constructed here, fitted only in Phase 4)

```
Logistic Regression  : engineer → select(feature set) → [log10 → StandardScaler](8 skewed) + StandardScaler(rest) + passthrough(steel type) → LogisticRegression
Random Forest        : engineer → select(feature set) → RandomForestClassifier
LightGBM             : engineer → select(feature set) → LGBMClassifier
```

All learned steps (the scalers and the classifier) sit inside one `Pipeline` and are refitted on each training fold by `cross_validate`. Validation and test rows never reach `fit`. The full methodology and the Phase 4–6 experiment plan are in `docs/METHODOLOGY.md`.
