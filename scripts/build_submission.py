"""Assemble the clean university submission package.

Creates  submission/Project27_Steel_Defect_Classifier/  (a self-contained copy of everything needed to read,
run, test and reproduce the project) and  submission/Project27_Steel_Defect_Classifier.zip.
Excluded: the virtual environment, caches, the two large reproducible reference models, the course PDFs,
and the submission folder itself. A manifest with SHA-256 checksums is written into the package.

Usage:  .venv\\Scripts\\python scripts\\build_submission.py
"""
from __future__ import annotations

import hashlib
import shutil
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "Project27_Steel_Defect_Classifier"
OUT = ROOT / "submission" / NAME
ZIP = ROOT / "submission" / f"{NAME}.zip"

INCLUDE = [
    "README.md", "REQUIREMENTS_CHECKLIST.md", "FINAL_AUDIT.md", "PROJECT_STATUS.md", "DECISIONS.md",
    "EXPERIMENT_LOG.md", "UI_REDESIGN.md", "FINAL_DELIVERY.md", "pytest.ini", "packages.txt", "requirements.txt", "requirements-dev.txt", ".gitignore", ".streamlit/config.toml",
    "app", "src", "scripts", "tests", "notebooks", "data", "reports/final_report", "reports/demo",
    "reports/figures", "reports/tables", "reports/experiments", "reports/data_quality_report.md",
    "docs/METHODOLOGY.md", "docs/DEPLOYMENT.md", "docs/DEMO.md", "docs/screenshots",
    "models/lgbm_temperature.joblib", "models/model_card.json", "models/known_settings.json",
    "models/feature_ranges.csv",
]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".venv"}


def wanted(p: Path) -> bool:
    return not (set(p.parts) & SKIP_PARTS) and p.suffix not in {".pyc", ".log"}


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    files = []
    for item in INCLUDE:
        src = ROOT / item
        if not src.exists():
            raise FileNotFoundError(item)
        for f in ([src] if src.is_file() else sorted(x for x in src.rglob("*") if x.is_file())):
            rel = f.relative_to(ROOT)
            if not wanted(rel):
                continue
            dst = OUT / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            files.append(rel)
    rows = []
    for rel in files:
        b = (OUT / rel).read_bytes()
        rows.append(f"| `{rel.as_posix()}` | {len(b) / 1024:,.0f} KB | `{hashlib.sha256(b).hexdigest()[:16]}` |")
    total = sum((OUT / r).stat().st_size for r in files) / 2**20
    manifest = [
        f"# Submission contents: Project 27, Steel Defect Type Classifier (SteelVision AI)",
        "",
        f"Built {time.strftime('%Y-%m-%d %H:%M')} by `scripts/build_submission.py`. {len(files)} files, {total:.1f} MB.",
        "",
        "## Start here",
        "| What | Where |",
        "|---|---|",
        "| Final report (PDF / editable DOCX) | `reports/final_report/FINAL_REPORT.pdf`, `reports/final_report/FINAL_REPORT.docx` |",
        "| Demo video (with captions) | `reports/demo/Project27_Demo.mp4` (+ `Project27_Demo.srt`) |",
        "| Install, run, test | `README.md` |",
        "| Notebooks 01–06 (executed) | `notebooks/` |",
        "| Trained pipeline (preprocessing + calibrated LightGBM) | `models/lgbm_temperature.joblib`, `models/model_card.json` |",
        "| Streamlit app (SteelVision AI) | `app/streamlit_app.py`, design in `UI_REDESIGN.md` |",
        "| Evaluation and SHAP figures | `reports/figures/` (06_* = final evaluation and SHAP) |",
        "| Requirements checklist / audit | `REQUIREMENTS_CHECKLIST.md`, `FINAL_AUDIT.md` |",
        "",
        "Not included: the virtual environment (recreate with `requirements.txt`), caches, and the two reference",
        "models (`rf_temperature.joblib`, 126 MB; `logreg_temperature.joblib`), which `scripts/run_phase6.py fit` recreates.",
        "",
        "## Files (size, first 16 hex digits of SHA-256)",
        "| File | Size | SHA-256 |",
        "|---|---|---|",
        *rows,
    ]
    (OUT / "SUBMISSION_CONTENTS.md").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                z.write(f, Path(NAME) / f.relative_to(OUT))
    print(f"{len(files) + 1} files, {total:.1f} MB -> {OUT}")
    print(f"zip: {ZIP} ({ZIP.stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
