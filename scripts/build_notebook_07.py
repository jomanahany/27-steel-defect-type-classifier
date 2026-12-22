"""Write and execute notebook 07 (extended analysis).

    python scripts/build_notebook_07.py

Cell sources live in scripts/notebook_cells/*.py: a `# %% [markdown]` line starts a text cell and a
`# %%` line starts a code cell. Heavy results are read from reports/experiments.
"""
import re
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
CELLS, OUT = ROOT / "scripts" / "notebook_cells", ROOT / "notebooks"


def build(src: Path) -> None:
    nb = nbf.v4.new_notebook(metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for part in re.split(r"^# %%", src.read_text(encoding="utf-8"), flags=re.M)[1:]:
        head, body = part.split("\n", 1)
        if "markdown" in head:
            nb.cells.append(nbf.v4.new_markdown_cell(re.sub(r"^# ?", "", body.strip(), flags=re.M)))
        else:
            nb.cells.append(nbf.v4.new_code_cell(body.strip()))
    for i, c in enumerate(nb.cells):
        c["id"] = f"cell-{i:02d}"
    NotebookClient(nb, timeout=900, resources={"metadata": {"path": str(OUT)}}).execute()
    for c in nb.cells:  # drop timestamps so that a rebuild gives a clean diff
        c.metadata.pop("execution", None)
    nbf.write(nb, OUT / f"{src.stem}.ipynb")
    print("built", src.stem, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in sorted(CELLS.glob("07_*.py")):
        build(f)
