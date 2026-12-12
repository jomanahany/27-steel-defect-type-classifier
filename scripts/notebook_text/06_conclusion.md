### Conclusion of Phase 6

- **Final performance (test, used once):** macro-F1 **0.807** [0.755, 0.848], accuracy 0.781, log loss 0.531, ECE 0.038. This is consistent with the cross-validation estimate of 0.826 ± 0.020.
- **The model is reliable** for the fault types with distinctive geometry: Z_Scratch, K_Scatch, Stains and Dirtiness all have F1 ≥ 0.86.
- **The model is limited** for Pastry, Bumps and Other_Faults (F1 0.62–0.72). These classes overlap in the measured features, and Other_Faults is a catch-all label.
- **The probabilities are trustworthy** (calibrated). Confidence-based triage, where predictions below 0.6 go to an inspector, raises accuracy on automatically sorted plates to about 0.87 while sorting about 79 % of them.
- **Scope:** the model is validated for production settings represented in training. For new settings, expect lower accuracy, mainly because of the reliance on plate thickness, conveyor length and steel type.
- **Explanations** are faithful to the model and stable across datasets. They are physically plausible for the distinctive classes. Logistic Regression confirms them for Pastry, Dirtiness and Z_Scratch.

The saved model is `models/lgbm_temperature.joblib`, documented in `models/model_card.json`. It is the artifact the Streamlit app (Phase 7) will load.
