"""Group-aware splitting: property_id is the group, so no property is in both sides."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from . import SEED


def holdout_split(groups, test_size: float = 0.2, seed: int = SEED):
    """Return (train_idx, test_idx) with disjoint property sets."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(gss.split(np.zeros(len(groups)), groups=groups))


def cv_folds(groups, n_splits: int = 5):
    """Materialised GroupKFold folds; reused for tuning AND the baseline."""
    n_groups = len(set(groups))
    k = min(n_splits, n_groups)
    if k < 2:
        raise ValueError("need at least 2 distinct properties in the training set for CV")
    return list(GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=groups))
