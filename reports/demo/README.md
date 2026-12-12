# Demo video

| File | What it is |
|---|---|
| `Project27_Demo.mp4` | The demo video: 5 min 29 s, 1920×1080 H.264, AAC audio, with captions burned in |
| `Project27_Demo.srt` | The same captions as a separate subtitle file, for players that let you switch captions on or off |
| `screenshots/` | Full-resolution stills taken from the same recording session; the final report uses them |
| `recording_log.json` | The time each scene starts in the video, the number of frames captured, the app URL and the recording time |
| `assets/narration.json` | The narration text, one entry per scene, based on `docs/DEMO.md` |
| `assets/slides.html` | The four framing slides: title, problem, model and results, summary |
| `assets/confusion_app.png` | The confusion matrix from the app's Model performance page, used on slide 3 |

## How it was made
- **The app sequences are real.** They were recorded from the running Streamlit app (`app/streamlit_app.py`, served at `http://localhost:8502`), which loaded `models/lgbm_temperature.joblib`.
- **The browser was driven automatically.** `scripts/make_demo_video.py` controlled Microsoft Edge with Playwright: it chose the example plates, pressed **Classify defect**, changed which class is explained, moved the review-threshold slider and switched between pages.
- **The screen was captured frame by frame** through the browser's DevTools screencast. Every prediction, probability and SHAP chart in the video was computed live by the app during the recording.
- **What the mouse pointer is.** The white circle is drawn by the script so that viewers can see where it clicks; it is not a real mouse pointer.
- **Two parts are not app footage:**
  - **The narrator is synthetic.** It is the built-in Windows voice "Microsoft Zira Desktop" (System.Speech), not a human recording.
  - **The opening and closing slides** are an HTML page; they are not part of the app.
- **Every number spoken or shown in the video** was checked against `reports/tables/06_test_metrics.csv` and the app's live output.

## Re-recording
To record the video again:
1. Install the extra tools: `.venv\Scripts\python -m pip install -r requirements-dev.txt`.
2. Start the app: `.venv\Scripts\streamlit run app\streamlit_app.py --server.port 8502 --server.address localhost --server.headless true`.
3. Run the recording script: `.venv\Scripts\python scripts\make_demo_video.py`.

The script requires Windows with Microsoft Edge installed. It overwrites the files in this folder.

If you prefer a human narrator, the scene timings in `recording_log.json` and the captions in the `.srt` file show where each part of the script falls.
