"""Cross-validation schemes and the production-setting grouping proxy.

Primary (approved):   RepeatedStratifiedKFold(5 x 3), random rows.
Secondary (approved Phase 3): StratifiedGroupKFold(5) x 3 shuffles, grouped by production
setting, which estimates performance on settings the model has never seen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold, StratifiedKFold

from . import config as C

N_SPLITS, N_REPEATS = 5, 3
GROUP_KEYS = ["Length_of_Conveyer", "Steel_Plate_Thickness", "TypeOfSteel_A300"]


def setting_groups(df: pd.DataFrame) -> pd.Series:
    """Production-setting ID (conveyor length x thickness x steel type), the best available
    proxy for plate/batch in the absence of real IDs."""
    return df[GROUP_KEYS].astype(int).astype(str).agg("|".join, axis=1).rename("setting")


def primary_cv(seed: int = C.RANDOM_STATE) -> RepeatedStratifiedKFold:
    return RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)


def tuning_cv(seed: int = C.RANDOM_STATE) -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)


def grouped_splits(X, y, groups, seeds=(42, 43, 44)):
    """Yield (train_idx, val_idx) for StratifiedGroupKFold over several shuffles."""
    for s in seeds:
        yield from StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=s).split(X, y, groups)


def fold_class_counts(splits, y: pd.Series) -> pd.DataFrame:
    rows = [pd.Series(np.asarray(y)[va]).value_counts().reindex(C.TARGETS).fillna(0).astype(int)
            for _, va in splits]
    return pd.DataFrame(rows).reset_index(drop=True)


def setting_lookup_probe(splits, y: pd.Series, groups: pd.Series) -> np.ndarray:
    """Leakage probe, not a model under study: predict each validation row as the majority
    class of its production setting in the training fold (global majority if unseen).
    High macro-F1 under random folds = setting identity alone is predictive and recurs
    across folds."""
    y, g = np.asarray(y).astype(str), np.asarray(groups)
    scores = []
    for tr, va in splits:
        lookup = pd.Series(y[tr]).groupby(g[tr]).agg(lambda s: s.value_counts().index[0])
        fallback = pd.Series(y[tr]).value_counts().index[0]
        pred = pd.Series(g[va]).map(lookup).fillna(fallback).values
        scores.append(f1_score(y[va], pred, average="macro"))
    return np.array(scores)
