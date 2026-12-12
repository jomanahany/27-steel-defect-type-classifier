**Observations.**
| Set | Features | VIF > 10 | Condition number (standardised) |
|---|---|---|---|
| (a) all | 27 | 17 | ≈1.7 × 10¹⁷ (singular) |
| (b) without A400 | 26 | 15 | ≈6.2 × 10⁵ |
| (c) also without X_Maximum, Y_Maximum, LogOfAreas | 23 | 8 | ≈65 |

- In (a) the A300/A400 pair is perfectly collinear, so its VIF is undefined and statsmodels reports about 10¹⁵. Dropping A400 brings A300's VIF to 1.6.
- `Y_Minimum`/`Y_Maximum` (VIF ≈ 2 × 10¹⁰) and `X_Minimum`/`X_Maximum` (≈3.5 × 10⁴) are near-copies of each other. With one of each pair removed, the remaining coordinate has VIF ≈ 1.1–1.4.
- In set (c), multicollinearity remains in the size block (`Sum_of_Luminosity` 257, `Pixels_Areas` 251, `Log_X_Index` 52, `X_Perimeter` 50, `Log_Y_Index` 38, `Orientation_Index` 38, `Y_Perimeter` 33, `Luminosity_Index` 13).

**Interpretation.** Removing 4 structural duplicates reduces the condition number by about 10,000× without losing information. The remaining VIFs reflect real, overlapping size measurements rather than duplicates. Whether to drop more features, combine them, or rely on L2 regularisation is a Phase 3 decision tested with cross-validation, as approved. No feature is removed here.
