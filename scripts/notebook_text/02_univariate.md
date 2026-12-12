**Observations.**
- The size and luminosity totals are strongly right-skewed: `Outside_X_Index` (skew 5.3, kurtosis 48), `Sum_of_Luminosity` (3.2), `Pixels_Areas` (3.1), `X_Perimeter` (2.8), `Y_Perimeter` (2.8). On a log10 scale they become roughly bell-shaped or bimodal (figure `02_histograms_log`).
- The dataset already contains log versions (`LogOfAreas`, `Log_X_Index`, `Log_Y_Index`), and these have |skew| ≤ 1.
- `SigmoidOfAreas` piles up at 1.0, because the sigmoid saturates for large defects.
- Steel type is strongly tied to class in the training set: **K_Scatch (313/313) and Stains (58/58) occur only on A400**, while Z_Scratch is 90 % A300 and Bumps 69 % A300.

**Interpretation.** Linear models will need a log or power transform of the raw heavy-tailed totals, fitted inside the pipeline. Tree models do not need one. Steel type is a strong but possibly plant-specific cue: a model may learn "A300 ⇒ not K_Scatch", which is only valid for this production mix.
