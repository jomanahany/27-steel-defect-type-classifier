# Demo script (about 6 minutes)

This is a walkthrough for presenting SteelVision AI live. A recorded version (5 min 29 s, captions, synthetic narration) is at `reports/demo/Project27_Demo.mp4`; `reports/demo/README.md` explains how it was made and how to re-record it.

1. **Start** the app with `.venv\Scripts\streamlit run app\streamlit_app.py`.
2. **Overview** (about 30 seconds)
   - Say what the system does and read the key figures.
   - The plate in the hero is a drawing. Its measurements and the prediction under it are real (example plate P004).
3. **Prediction studio** (about 1.5 minutes)
   - Under *Start from example plate*, pick `P003` and press **Classify defect**.
   - The report says **Stains** at 83 % confidence, and the plate is auto-sorted. The dashed line on the bars is the review threshold.
   - The SHAP chart shows that the small defect area (`Pixels_Areas = 12`) is the strongest push toward Stains, followed by `Sum_of_Luminosity`. This matches the EDA: stains are small regions.
   - Switch *Explain the score of* to **Bumps** to show why the runner-up lost.
   - Pick `P014` to show the caution about production-setting variables, and `P011` to show a plate that goes to the inspector.
4. **Batch queue** (about 1.5 minutes)
   - The example batch of 28 plates loads automatically. At threshold 0.60, 19 plates are auto-sorted and 9 go to the inspector.
   - The review queue lists the least confident plates first. Plate P028 is Other_Faults at 45 % against K_Scatch at 44 %, a genuinely ambiguous case.
   - Move the **Review threshold** slider in the sidebar. At 0.80, 12 plates go to the inspector. On the test set, 0.60 auto-sorts about 79 % of plates at 87 % accuracy.
   - Upload a broken CSV (type text into a number, or delete a column). The app names the problem and still predicts the valid rows.
5. **AI insights** (about 45 seconds): global importance, then the heatmap of all seven faults.
6. **Model performance** (about 1 minute)
   - Show the test scores with confidence intervals and the confusion matrix.
   - Read the limitations aloud:
     - Pastry, Bumps and Other_Faults are confused with one another.
     - The model is reliable only for production settings it has seen.
     - The rare classes have few test rows.
     - Explanations describe the model's behaviour, not physical causes.
7. **Quality insights** (about 15 seconds): patterns in the historical data. It is not live monitoring.
