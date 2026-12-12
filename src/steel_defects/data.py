"""Loading the raw UCI file, building the single-label target, and the fixed train/test split."""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from . import config as C


def extract_zip_if_needed(raw_dir: Path = C.DATA_RAW) -> None:
    """Extract the official UCI zip into raw_dir if Faults.NNA is not there yet."""
    if (raw_dir / C.RAW_DATA_FILE).exists():
        return
    zips = sorted(raw_dir.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"Neither {C.RAW_DATA_FILE} nor a zip found in {raw_dir}")
    with zipfile.ZipFile(zips[0]) as zf:
        for name in zf.namelist():
            base = Path(name).name
            if base in (C.RAW_DATA_FILE, C.RAW_NAMES_FILE):
                (raw_dir / base).write_bytes(zf.read(name))


def read_column_names(raw_dir: Path = C.DATA_RAW) -> list[str]:
    """Column names from the UCI names file; falls back to the documented list."""
    path = raw_dir / C.RAW_NAMES_FILE
    expected = C.FEATURES + C.TARGETS
    if not path.exists():
        return expected
    names = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    if names != expected:
        raise ValueError(f"Names file differs from documented schema:\n{names}")
    return names


def load_raw(raw_dir: Path = C.DATA_RAW) -> pd.DataFrame:
    """Raw 34-column frame (27 features + 7 one-hot fault columns), untouched."""
    extract_zip_if_needed(raw_dir)
    names = read_column_names(raw_dir)
    df = pd.read_csv(raw_dir / C.RAW_DATA_FILE, sep=r"\s+", header=None, names=names)
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the 7 one-hot fault columns into one categorical label.

    Raises if any row does not have exactly one active fault, so a malformed
    target can never be silently resolved by argmax.
    """
    onehot = df[C.TARGETS]
    n_active = onehot.sum(axis=1)
    if not (n_active == 1).all():
        bad = int((n_active != 1).sum())
        raise ValueError(f"{bad} rows do not have exactly one fault label")
    out = df.drop(columns=C.TARGETS).copy()
    out[C.TARGET] = pd.Categorical(onehot.idxmax(axis=1), categories=C.TARGETS)
    return out


def load_dataset() -> pd.DataFrame:
    """27 features + single 'Fault' label."""
    return add_target(load_raw())


def make_split(df: pd.DataFrame, path: Path | None = None) -> pd.DataFrame:
    """Fixed stratified 80/20 split, persisted as row indices so every phase uses the same rows.

    The test rows are written once and never used for EDA or modelling decisions.
    """
    from sklearn.model_selection import train_test_split

    path = path or C.DATA_PROCESSED / "split_indices.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0)
    _, test_idx = train_test_split(
        df.index, test_size=C.TEST_SIZE, stratify=df[C.TARGET], random_state=C.RANDOM_STATE
    )
    split = pd.Series("train", index=df.index, name="split")
    split.loc[test_idx] = "test"
    path.parent.mkdir(parents=True, exist_ok=True)
    split.to_frame().to_csv(path)
    return split.to_frame()


def train_test_frames(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    split = make_split(df)["split"].reindex(df.index)
    return df[split == "train"].copy(), df[split == "test"].copy()
