**Observations.**
- **Fold feasibility.** Stratified folds hold 11–12 Stains and 8–9 Dirtiness rows each. Grouped folds are uneven: Stains ranges from 0 to 30 per fold, and 6 of 15 grouped folds have fewer than 3 Stains. Z_Scratch ranges from 13 to 53.
- **Leakage probe.** Predicting a row by the majority class of its production setting reaches **macro-F1 0.67 ± 0.03 under random-row CV**, but only **0.07 under grouped CV**. 0.07 is the score of always predicting the majority class, because grouped folds never repeat a setting.
- **93.8 % of test rows** come from a setting that also appears in training.

**Interpretation.**
- Three plant-context columns (conveyor length, thickness, steel type) recall most of the label under random CV. A model can therefore score well partly by *recognising the setting* rather than the defect's shape and luminosity.
- This is not leakage in the strict sense, because these columns are known at inspection time and settings do recur on a real line. It does define the scope of the result: the approved stratified test set measures performance **on known production settings**.
- Because grouped folds can contain no Stains at all, per-fold macro-F1 is undefined or biased for them. Grouped results are therefore computed on **pooled out-of-fold predictions per repeat**, where every training row is predicted exactly once, rather than averaged over folds.

**Decision.** The approved stratified CV remains the **primary** scheme for baselines, tuning and selection. Grouped CV by setting is a **secondary robustness check**, reported for every baseline and final candidate and used as a tie-breaker. The test split stays as approved, and its scope (known settings) is stated in the report.
