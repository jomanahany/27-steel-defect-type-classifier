# 03 · Preprocessing and Validation Design

**Project 27: Steel Defect Type Classifier** (Phase 3)

This notebook gathers the evidence behind the methodology in `docs/METHODOLOGY.md`. It answers four design questions before any classifier is trained:

1. Can the four redundant features be removed without losing information?
2. Without plate or batch IDs, what is the best grouping proxy, and is grouped validation feasible for the rare classes?
3. How much would random-row CV be inflated by recurring production settings?
4. Do the preprocessing pipelines behave correctly: fitted on training folds only, with no NaN/inf and the expected feature counts?

All analysis uses **training rows only**. The test set is touched in exactly one place, to count how many test rows share a production setting with training (setting IDs only, no labels and no features).
