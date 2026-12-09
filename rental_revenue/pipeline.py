"""scikit-learn pipelines and the (small, documented) tuning search spaces."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import SEED
from .schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES

# Search spaces (kept small on purpose: ~3k rows, 5-fold CV).
RIDGE_GRID = {"model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]}
RF_GRID = {
    "model__max_depth": [6, 12, None],
    "model__min_samples_leaf": [1, 5, 20],
}
RF_FIXED = {"n_estimators": 200}


def build_preprocessor(scale: bool) -> ColumnTransformer:
    # keep_empty_features: a column that is entirely missing in a fold stays (as 0).
    # add_indicator: lets the model see *that* a value was missing.
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True,
                                          keep_empty_features=True))]
    if scale:  # scaling matters for the linear model only
        num_steps.append(("scale", StandardScaler()))
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), list(NUMERIC_FEATURES)),
        ("cat", cat, list(CATEGORICAL_FEATURES)),
    ])


def baseline_pipeline() -> Pipeline:
    return Pipeline([("prep", build_preprocessor(scale=False)),
                     ("model", DummyRegressor(strategy="median"))])


def ridge_pipeline() -> Pipeline:
    return Pipeline([("prep", build_preprocessor(scale=True)),
                     ("model", Ridge(random_state=SEED))])


def rf_pipeline() -> Pipeline:
    return Pipeline([("prep", build_preprocessor(scale=False)),
                     ("model", RandomForestRegressor(random_state=SEED, n_jobs=1, **RF_FIXED))])
