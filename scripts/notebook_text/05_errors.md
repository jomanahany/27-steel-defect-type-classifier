### What the error analysis shows

**About 82 % of LightGBM's errors are within the Pastry / Bumps / Other_Faults trio.** That is roughly 254 of 311 errors per repeat. The largest flows per repeat are:
- Other_Faults predicted as Bumps: about 99
- Bumps predicted as Other_Faults: about 72
- Other_Faults predicted as Pastry: about 31
- Pastry predicted as Other_Faults: about 24

**These errors come from overlap in the data, not from a weakness the model could fix.**
- For a misclassified trio row, its 10 nearest training neighbours carry the *predicted* label more often (median 40 %) than the *true* label (30 %). These rows sit inside the other class's region of feature space, so no smooth decision rule can separate them with these 23 features.
- Even correctly classified Bumps and Other_Faults rows have only about 60 % same-label neighbours. For K_Scatch the figure is 96 %.
- Other_Faults is a catch-all category by construction.

**No feature engineering is proposed.**
- Phase 4 already tested the only physically motivated additions (mean luminosity and luminosity range) on the same splits. The change was at most 0.007 and not significant.
- Adding features to separate points that genuinely overlap adds complexity without new information. The methodology rules out engineering that is not justified.
- What would help is new information, such as image texture or plate and batch identifiers. That is outside the scope of this tabular dataset.

**A justified operational improvement is to use the calibrated confidence.**
- Median top-class confidence is 0.89 for correct predictions and 0.59 for errors.
- If predictions below 0.6 go to a human inspector, 78 % of defects are sorted automatically at 88 % accuracy and 0.89 macro-F1. Sorting everything automatically gives 80 % accuracy and 0.83 macro-F1.
- This only makes sense because the probabilities are calibrated. It is proposed as a feature of the app; the classifier itself does not change.
- The threshold is a business choice. The curve is shown to support that choice.
