# Launch, GitHub and Streamlit Cloud guide

## 1. Run locally (verified)
```powershell
cd "D:\level 3\machine learning\27_Steel_Defect_Type_Classifier"
.venv\Scripts\streamlit run app\streamlit_app.py
```
The app opens at http://localhost:8501. Stop it with Ctrl+C.
- **What it loads:** `models/lgbm_temperature.joblib` together with `models/model_card.json`, `known_settings.json` and `feature_ranges.csv`. It never retrains.
- **Fresh machine:** create the environment first.
  ```powershell
  python -m venv .venv
  .venv\Scripts\python -m pip install -r requirements.txt
  ```

## 2. Deployment readiness (checked on 2026-12-12)
| Check | Result |
|---|---|
| Entry point | `app/streamlit_app.py`. It adds `src/` and `app/` to the import path itself, so it works from the repository root, which is where Community Cloud starts every app. |
| Dependency file | `app/requirements.txt`, the app's runtime packages only (pinned to the versions that trained the model). Community Cloud looks for a dependency file in the entry point's folder before the repository root, so this lean file is used instead of the full research `requirements.txt`. |
| Linux wheels | Every package and dependency in `app/requirements.txt` resolves to a ready-made Linux x86-64 wheel for Python 3.14 (`pip download --platform manylinux… --python-version 3.14 --only-binary=:all:`), so nothing has to be compiled during the build. |
| Clean install | A new, empty virtual environment with only `app/requirements.txt` (plus pytest) passed all 38 app tests. These include the Streamlit page runs and the check that the saved model reproduces the reported test predictions. Tested on Windows; the Linux build was confirmed by the live deployment. |
| System library | `packages.txt` installs `libgomp1`, which LightGBM needs on Linux. |
| Model file size | The deployed model is about 13 MB and versioned. The large reference models are in `.gitignore`. |
| Secrets | The app needs none. `.streamlit/secrets.toml` is ignored anyway. |
| Config | `.streamlit/config.toml`: dark SteelVision theme, viewer toolbar, 20 MB upload limit, no usage statistics. |

## 3. Put the project on GitHub (your account, your decision)
**Done on 2026-12-12:** the project is in the public repository https://github.com/jomanahany/27-steel-defect-type-classifier. To upload later changes:
```powershell
git add -A
git commit -m "Describe the change"
git push
```
The steps below show how to set this up again on another computer or account.

1. **Install Git** (once), then open a new PowerShell window:
   ```powershell
   winget install --id Git.Git -e
   ```
2. **Set your identity** (once). This name and e-mail will be public in the commit history:
   ```powershell
   git config --global user.name "Your Name"
   ```
   ```powershell
   git config --global user.email "you@example.com"
   ```
3. **Create the local repository and the first commit:**
   ```powershell
   cd "D:\level 3\machine learning\27_Steel_Defect_Type_Classifier"
   git init -b main
   git add .
   git status
   git commit -m "Project 27: steel defect type classifier"
   ```
   In the `git status` output, check that `.venv/`, `submission/`, the two reference models and any `__pycache__` folders are **not** listed. `.gitignore` already excludes them.
4. **Create an empty repository on GitHub.**
   - Go to https://github.com/new, choose a name such as `27-steel-defect-type-classifier`, and choose **Private** (you can make it public later).
   - Do not add a README, `.gitignore` or licence there.
5. **Connect and push.** GitHub shows the exact commands; they look like this:
   ```powershell
   git remote add origin https://github.com/<your-user>/27-steel-defect-type-classifier.git
   git push -u origin main
   ```
   The first push opens a browser window to sign in to GitHub (Git Credential Manager). Never paste a password or token into a file in this project.

A licence is not included, because choosing one is your decision. Without a licence, others may view the code but not reuse it. The data set itself is CC BY 4.0 and is credited in `data/README.md`.

## 4. Deploy on Streamlit Community Cloud
**Done on 2026-12-12:** https://steelvision-ai.streamlit.app/. Every push to `main` updates the app automatically. The steps below show how to deploy it again.

1. Sign in at https://share.streamlit.io with your GitHub account. Allow access to the repository when asked; a private repository needs that permission.
2. Choose **Create app**, then **Deploy a public app from GitHub** (or **Yup, I have an app**).
3. Fill in the form:
   - Repository: `<your-user>/27-steel-defect-type-classifier`
   - Branch: `main`
   - Main file path: `app/streamlit_app.py`
4. Open **Advanced settings** and set **Python version** to **3.14**. The saved scikit-learn pipeline must be loaded with the same library versions it was trained with, and the pinned versions were tested on 3.14. Changing the version later means deleting and redeploying the app.
5. Click **Deploy**. The first build takes a few minutes.
6. **Smoke test:**
   - Open the **Batch queue** page. The example batch should show 28 plates predicted, 19 auto-sorted and 9 for the inspector at threshold 0.60.
   - The sidebar should show `File sha256 d983f8ff01…`.
7. **Who can see it.** A Community Cloud app is public by default, even when the repository is private. In the app's **Settings → Sharing** you can restrict it to invited viewers.

If the build fails, open **Manage app → Logs**. The usual cause is a Python version other than 3.14.

Sources (Streamlit documentation):
- [App dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
- [File organization](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization)
- [Deploy your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [Upgrade the Python version](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python)

## 5. Updating the model
1. Delete `models/*.joblib`.
2. Run `scripts/run_phase6.py fit`.
3. Regenerate the reference files:
   ```powershell
   .venv\Scripts\python -c "import sys; sys.path.insert(0,'src'); from steel_defects import inference as I; I.build_reference_files()"
   ```
4. Run the tests.

`tests/test_app.py::test_saved_model_reproduces_phase6_test_predictions` will then fail **by design**. The failure signals that the reported test metrics no longer describe the deployed file.
