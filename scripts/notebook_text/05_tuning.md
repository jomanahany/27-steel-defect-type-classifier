### Reading the search and the complexity curves

**A training score near 1.0 is not, on its own, over-fitting.** Boosted trees and random forests routinely fit their training rows almost perfectly. What matters is where the **validation** curve stops improving.

- **LightGBM**
  - **Number of leaves.** Validation macro-F1 rises up to 16 leaves (0.830), then plateaus or slips slightly at 31–63. At 8 leaves it loses about 0.015, roughly one fold standard deviation; at 4 leaves it loses 0.05.
  - **Number of rounds.** Flat from 200 to 800 rounds, and worse at 1,600.
  - **Minimum child samples.** Flat between 2 and 10, and worse from 20 upward.
  - **The chosen point.** The selected configuration (16 leaves, 200 rounds, learning rate 0.03, 50 % column sample, depth 8) sits **at the start of every plateau**. That makes it the simplest point that is not measurably worse. Only 3 of the 60 candidates fall within one standard error of the best, and the best is also the simplest of the three.
  - **Not smaller than the default.** Its raw leaf count is about 22k against the default's 21k, counted across 7 classes and all rounds. The regularisation comes from **shrinkage**: a lower learning rate and feature subsampling. That matters most for the probabilities (see §3).
- **Random Forest**
  - Deeper, finer trees help up to depth 12 and a minimum leaf size of 2, and the curve is flat beyond that.
  - Tighter limits (leaf size ≥ 5 or depth ≤ 8) cost 0.02–0.05.
  - The share of features tried at each split is flat between 0.2 and 0.5.
  - The forest is not limited by capacity, so tuning has little room to help.
- **Logistic Regression**
  - The curve is flat from α = 0.03 to α = 1, that is C from 33 down to 1. Stronger penalties underfit sharply.
  - The one-standard-error choice is α = 1 with an L1 penalty. It scores the same as the best and drops some coefficients, which makes the model easier to read.
