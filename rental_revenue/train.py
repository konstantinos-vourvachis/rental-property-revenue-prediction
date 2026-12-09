"""Training: holdout first, then tune on the training part only."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV

from . import SEED, __version__
from .pipeline import RF_GRID, RIDGE_GRID, baseline_pipeline, rf_pipeline, ridge_pipeline
from .schema import FEATURE_COLUMNS, ID_FIELD, load_records, to_frame
from .splits import cv_folds, holdout_split

NAMES = {"baseline": "DummyRegressor(median)", "ridge": "Ridge", "random_forest": "RandomForestRegressor"}


def data_facts(records: list) -> dict:
    """Currency / period / source must be unique across training data."""
    def uniq(key):
        return sorted({str(r.get(key)) for r in records})
    cur, per = uniq("currency"), uniq("revenue_period")
    if len(cur) != 1 or len(per) != 1:
        raise ValueError(f"mixed currencies {cur} or revenue periods {per}; one of each is required")
    src = [s for s in uniq("data_source") if s != "None"]
    return {"currency": cur[0], "revenue_period": per[0],
            "data_source": ", ".join(src) if src else "user-supplied (unlabeled source)",
            "synthetic": src == ["synthetic"]}


def _counts(frame: pd.DataFrame) -> dict:
    return {"records": int(len(frame)), "properties": int(frame[ID_FIELD].nunique())}


def train(data_path, out_dir, seed: int = SEED, test_size: float = 0.2, n_folds: int = 5) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = load_records(data_path, require_target=True)
    facts = data_facts(records)
    frame = to_frame(records)

    tr_idx, te_idx = holdout_split(frame[ID_FIELD].to_numpy(), test_size, seed)
    train_df = frame.iloc[tr_idx].reset_index(drop=True)
    test_df = frame.iloc[te_idx]
    assert not set(train_df[ID_FIELD]) & set(test_df[ID_FIELD])

    X, y, groups = train_df[FEATURE_COLUMNS], train_df["y"].to_numpy(), train_df[ID_FIELD].to_numpy()
    folds = cv_folds(groups, n_folds)

    # Baseline: refit on every training fold, scored on the same validation folds.
    base_fold = []
    for tr, va in folds:
        m = clone(baseline_pipeline()).fit(X.iloc[tr], y[tr])
        base_fold.append(float(mean_absolute_error(y[va], m.predict(X.iloc[va]))))

    cv = {"baseline": {"mae": float(np.mean(base_fold)), "fold_maes": base_fold,
                       "best_params": {"strategy": "median"}}}
    fitted = {}
    for key, est, grid in (("ridge", ridge_pipeline(), RIDGE_GRID),
                           ("random_forest", rf_pipeline(), RF_GRID)):
        gs = GridSearchCV(est, grid, scoring="neg_mean_absolute_error", cv=folds,
                          refit=True, n_jobs=1)
        gs.fit(X, y)  # same pre-built group folds => no leakage across properties
        i = gs.best_index_
        fold_maes = [float(-gs.cv_results_[f"split{k}_test_score"][i]) for k in range(len(folds))]
        cv[key] = {"mae": float(-gs.best_score_), "fold_maes": fold_maes,
                   "best_params": {k.removeprefix("model__"): v for k, v in gs.best_params_.items()},
                   "grid": {k.removeprefix("model__"): v for k, v in grid.items()}}
        fitted[key] = gs.best_estimator_  # refit on the full training set

    selected = min(("ridge", "random_forest"), key=lambda k: cv[k]["mae"])
    baseline_full = baseline_pipeline().fit(X, y)

    joblib.dump(fitted[selected], out / "model.joblib")
    joblib.dump(baseline_full, out / "baseline.joblib")
    meta = {**facts, "selected": selected, "selected_name": NAMES[selected],
            "feature_columns": FEATURE_COLUMNS, "seed": seed, "sklearn_version": sklearn.__version__,
            "package_version": __version__, "task": "unseen-property monthly revenue estimate"}
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2))
    split = {
        "seed": seed, "test_size": test_size, "data_path": str(data_path),
        "train_property_ids": sorted(set(train_df[ID_FIELD])),
        "test_property_ids": sorted(set(test_df[ID_FIELD])),
        "counts": {"all": _counts(frame), "train": _counts(train_df), "test": _counts(test_df)},
        "folds": [{"train": _counts(train_df.iloc[tr]), "validation": _counts(train_df.iloc[va])}
                  for tr, va in folds],
    }
    (out / "split.json").write_text(json.dumps(split, indent=2))
    cv_doc = {"selected": selected, "scoring": "neg_mean_absolute_error (reported as positive MAE)",
              "n_folds": len(folds), "estimators": cv}
    (out / "cv_results.json").write_text(json.dumps(cv_doc, indent=2))
    return {"meta": meta, "split": split, "cv": cv_doc}
