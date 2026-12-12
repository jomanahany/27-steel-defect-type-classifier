"""One-command project check: files, model, dependencies, results, links, secrets and tests.

Run it after an interruption to see whether the project is intact.
Usage:  .venv\\Scripts\\python scripts\\check_project.py [--no-tests]
Exit code 0 means every check passed.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_SHA = "d983f8ff01f5157d82cc459fc980c0d52531ef1bb42cbc899688c976d3c4da02"
NEEDED = ["README.md", "UI_REDESIGN.md", "PROJECT_STATUS.md", "FINAL_DELIVERY.md", "requirements.txt", "app/streamlit_app.py",
          "app/requirements.txt", "models/model_card.json", "models/known_settings.json", "models/feature_ranges.csv",
          "data/processed/split_indices.csv", "data/sample/sample_batch.csv", "reports/final_report/FINAL_REPORT.pdf",
          "reports/final_report/FINAL_REPORT.docx", "reports/demo/Project27_Demo.mp4", "docs/screenshots/overview.png"]
SKIP = {".venv", "submission", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".git", "university"}
TEXT = {".py", ".md", ".txt", ".json", ".csv", ".toml", ".css", ".html", ".ini", ".srt"}
SECRET = re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY"
                    r"|[\w.+-]+@(?:gmail|outlook|hotmail|yahoo)\.com|[A-Z]:\\+Users\\+\w+")
failed = []


def check(name: str, problems: list) -> None:
    print(f"{'FAIL' if problems else 'ok  '}  {name}" + (f": {problems[:5]}" if problems else ""))
    if problems:
        failed.append(name)


def main() -> int:
    files = [p for p in ROOT.rglob("*") if p.is_file() and not set(p.relative_to(ROOT).parts) & SKIP]
    check("required files", [f for f in NEEDED if not (ROOT / f).exists()])
    model = ROOT / "models/lgbm_temperature.joblib"
    check("model file unchanged", [] if model.exists() and hashlib.sha256(model.read_bytes()).hexdigest() == MODEL_SHA else [model.name])

    pins = re.findall(r"^([\w.-]+)==([\w.]+)", (ROOT / "requirements.txt").read_text(encoding="utf-8"), re.M)
    wrong = []
    for name, version in pins:
        try:
            have = md.version(name)
        except md.PackageNotFoundError:
            have = "missing"
        if have != version:
            wrong.append(f"{name} {have}, expected {version}")
    check(f"{len(pins)} pinned packages", wrong)
    check("dependencies are consistent", [] if subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True).returncode == 0 else ["run: pip check"])

    bad = []
    for nb in sorted((ROOT / "notebooks").glob("*.ipynb")):
        cells = [c for c in json.loads(nb.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
        if any(c["execution_count"] is None or any(o["output_type"] == "error" for o in c["outputs"]) for c in cells):
            bad.append(nb.name)
    check("notebooks executed without errors", bad if len(list((ROOT / "notebooks").glob("*.ipynb"))) == 6 else ["expected 6 notebooks"])

    broken = []
    for doc in [p for p in files if p.suffix == ".md" and "notebook_text" not in p.parts]:
        for link in re.findall(r"\]\(([^)#\s]+)\)", doc.read_text(encoding="utf-8")):
            if not link.startswith(("http", "mailto:")) and not (doc.parent / link).exists():
                broken.append(f"{doc.name} -> {link}")
    check("links in the documents", broken)
    check("no secrets or private details", [str(p.relative_to(ROOT)) for p in files
                                            if p.suffix in TEXT and SECRET.search(p.read_text(encoding="utf-8", errors="ignore"))])
    ignored = {"rf_temperature.joblib", "logreg_temperature.joblib"}
    check("no file above GitHub's 100 MB limit", [p.name for p in files if p.stat().st_size > 95 * 2**20 and p.name not in ignored])
    if "--no-tests" not in sys.argv:
        run = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
        last = (run.stdout.strip().splitlines() or ["no output"])[-1]
        check(f"automated tests ({last})", [] if run.returncode == 0 else [last])
    print("ALL CHECKS PASSED" if not failed else f"FAILED: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
