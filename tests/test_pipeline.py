import json

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error

from rental_revenue import schema
from rental_revenue.cli import main
from rental_revenue.evaluate import improvement, render_report, render_results_table, segment_table
from rental_revenue.pipeline import baseline_pipeline, rf_pipeline
from rental_revenue.schema import FEATURE_COLUMNS, SchemaError, flatten_record, to_frame, validate_record
from rental_revenue.splits import cv_folds, holdout_split
from rental_revenue.synthetic import generate, write_jsonl


# ---- split integrity -------------------------------------------------------
def test_holdout_split_disjoint_deterministic(frame):
    g = frame["property_id"].to_numpy()
    tr, te = holdout_split(g, 0.2, 42)
    assert not set(g[tr]) & set(g[te])
    assert len(tr) + len(te) == len(g)
    tr2, te2 = holdout_split(g, 0.2, 42)
    assert (tr == tr2).all() and (te == te2).all()


def test_cv_folds_group_integrity(frame):
    g = frame["property_id"].to_numpy()
    folds = cv_folds(g, 5)
    assert len(folds) == 5
    val_all = np.concatenate([va for _, va in folds])
    assert sorted(val_all) == list(range(len(g)))  # every record validated exactly once
    for tr, va in folds:
        assert not set(g[tr]) & set(g[va])


# ---- baseline and MAE ------------------------------------------------------
def test_baseline_is_training_median_and_mae_matches_manual(frame):
    X, y = frame[FEATURE_COLUMNS], frame["y"].to_numpy()
    base = baseline_pipeline().fit(X.iloc[:100], y[:100])
    assert isinstance(base.named_steps["model"], DummyRegressor)
    pred = base.predict(X.iloc[100:])
    assert np.allclose(pred, np.median(y[:100]))
    assert mean_absolute_error(y[100:], pred) == pytest.approx(np.abs(y[100:] - np.median(y[:100])).mean())


def test_improvement_formulas():
    red, pct = improvement(200.0, 150.0)
    assert red == 50.0 and pct == pytest.approx(25.0)
    red, pct = improvement(100.0, 130.0)  # baseline wins: negative preserved
    assert red == -30.0 and pct == pytest.approx(-30.0)
    assert improvement(0.0, 5.0) == (-5.0, None)


def _metrics(base, model, synthetic=True):
    red, pct = improvement(base, model)
    return {
        "dataset": {"data_source": "synthetic", "synthetic": synthetic, "currency": "USD",
                    "revenue_period": "month", "data_file": "x.jsonl", "task": "t", "seed": 42},
        "splits": {k: {"records": 10, "properties": 2} for k in ("all", "train", "test")} | {"cv_folds": []},
        "cv": {"n_folds": 5, "estimators": {k: {"mae": 1.0, "fold_maes": [1.0], "best_params": {}}
                                            for k in ("baseline", "ridge", "random_forest")}},
        "selected": "ridge",
        "holdout": {"baseline_mae": base, "model_mae": model, "signed_mae_reduction": red,
                    "pct_improvement": pct, "records": 10, "properties": 2},
        "segments": {"property_type": [{"segment": "House", "records": 10, "properties": 2,
                                        "baseline_mae": base, "model_mae": model}]},
        "weighting": "record",
    }


def test_report_preserves_negative_and_undefined():
    assert "-30.00%" in render_results_table(_metrics(100.0, 130.0))
    assert "undefined" in render_report(_metrics(0.0, 5.0))
    assert "SYNTHETIC" in render_report(_metrics(100.0, 50.0))
    assert "SYNTHETIC" not in render_report(_metrics(100.0, 50.0, synthetic=False))


def test_segment_table_counts(frame):
    y = frame["y"].to_numpy()
    rows = segment_table(frame, y, np.zeros(len(y)), y)
    assert sum(r["records"] for r in rows) == len(frame)
    assert all(r["model_mae"] == 0 for r in rows)


# ---- leakage exclusion -----------------------------------------------------
def test_excluded_fields_not_features(frame):
    for f in schema.EXCLUDED_FIELDS:
        assert f not in FEATURE_COLUMNS
    assert {"nights_booked", "occupancy_rate", "review_count_end_of_period"} <= set(schema.EXCLUDED_FIELDS)
    assert "property_id" in frame.columns  # retained for splitting/tracing, not a feature


# ---- missing optional fields / amenities -----------------------------------
def test_empty_vs_unknown_amenities():
    base = {"property_id": "a", "period_start": "2025-03-01"}
    unknown = flatten_record(base)
    null = flatten_record({**base, "amenities": None})
    empty = flatten_record({**base, "amenities": []})
    assert unknown["amenities_known"] == 0 and np.isnan(unknown["amenity_wifi"])
    assert null["amenities_known"] == 0
    assert empty["amenities_known"] == 1 and empty["amenity_wifi"] == 0 and empty["amenities_count"] == 0


def test_minimal_record_predicts(records):
    from sklearn.pipeline import Pipeline  # noqa: F401
    f = to_frame(records)
    pipe = rf_pipeline().set_params(model__n_estimators=10).fit(f[FEATURE_COLUMNS], f["y"])
    mini = to_frame([{"property_id": "m", "period_start": "2025-05-01"}])
    assert np.isfinite(pipe.predict(mini[FEATURE_COLUMNS])).all()


def test_schema_rejects_bad_records():
    assert validate_record({"property_id": "x", "period_start": "2025-01-01", "bedrooms": "3"}, False)
    assert validate_record({"property_id": "x", "period_start": "2025-01"}, False)
    assert validate_record({"property_id": "x", "period_start": "2025-01-01", "bedrooms": True}, False)
    assert validate_record({"property_id": "x", "period_start": "2025-01-01"}, True)  # no target
    assert not validate_record({"property_id": "x", "period_start": "2025-01-01"}, False)


def test_flatten_nested():
    r = flatten_record({"property_id": "a", "period_start": "2025-03-01",
                        "location": {"city": "Denver", "latitude": 1.5},
                        "host": {"is_superhost": True}})
    assert r["location_city"] == "Denver" and r["location_latitude"] == 1.5
    assert r["host_is_superhost"] == 1.0 and np.isnan(r["host_years_hosting"]) and r["period_month"] == "03"


# ---- unseen categories -----------------------------------------------------
def test_unseen_categories_do_not_crash(frame):
    pipe = rf_pipeline().set_params(model__n_estimators=10).fit(frame[FEATURE_COLUMNS], frame["y"])
    new = to_frame([{"property_id": "u", "period_start": "2025-02-01", "property_type": "Igloo",
                     "location": {"city": "Atlantis"}, "bedrooms": 2}])
    assert np.isfinite(pipe.predict(new[FEATURE_COLUMNS])).all()


# ---- save / reload / CLI ---------------------------------------------------
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    write_jsonl(generate(50, 3), d / "data.jsonl")
    assert main(["train", "--data", str(d / "data.jsonl"), "--model-dir", str(d / "m"), "--folds", "3"]) == 0
    return d


def test_reload_predicts_identically_without_retraining(trained, tmp_path):
    pipe = joblib.load(trained / "m" / "model.joblib")
    frame = to_frame(generate(10, 99))
    first = pipe.predict(frame[FEATURE_COLUMNS])
    joblib.dump(pipe, tmp_path / "again.joblib")
    assert np.allclose(first, joblib.load(tmp_path / "again.joblib").predict(frame[FEATURE_COLUMNS]))


def test_predict_cli_preserves_order_ids_and_metadata(trained, tmp_path):
    inp = tmp_path / "in.jsonl"
    rows = [{"property_id": 7, "period_start": "2025-06-01"},
            {"property_id": "B", "period_start": "2025-01-01", "property_type": "Yurt", "amenities": []},
            {"property_id": "A", "period_start": "2025-01-01", "amenities": None}]
    inp.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = tmp_path / "out.jsonl"
    assert main(["predict", "--model-dir", str(trained / "m"), "--input", str(inp), "--output", str(out)]) == 0
    got = [json.loads(l) for l in out.read_text().splitlines()]
    assert [g["property_id"] for g in got] == [7, "B", "A"]
    assert [g["input_index"] for g in got] == [0, 1, 2]
    assert all(g["currency"] == "USD" and g["revenue_period"] == "month" and g["trained_on"] == "synthetic"
               for g in got)


def test_predict_rejects_currency_mismatch(trained, tmp_path):
    inp = tmp_path / "in.jsonl"
    inp.write_text(json.dumps({"property_id": "x", "period_start": "2025-01-01", "currency": "EUR"}) + "\n")
    assert main(["predict", "--model-dir", str(trained / "m"), "--input", str(inp),
                 "--output", str(tmp_path / "o.jsonl")]) == 2


def test_evaluate_cli_matches_manual_mae(trained, tmp_path):
    rd = tmp_path / "README.md"
    rd.write_text("x\n<!-- RESULTS:START -->\n<!-- RESULTS:END -->\n")
    m = tmp_path / "metrics.json"
    assert main(["evaluate", "--data", str(trained / "data.jsonl"), "--model-dir", str(trained / "m"),
                 "--metrics", str(m), "--report", str(tmp_path / "r.md"), "--readme", str(rd)]) == 0
    met = json.loads(m.read_text())
    split = json.loads((trained / "m" / "split.json").read_text())
    f = to_frame(schema.load_records(trained / "data.jsonl", True))
    test = f[f["property_id"].isin(split["test_property_ids"])]
    pipe = joblib.load(trained / "m" / "model.joblib")
    manual = mean_absolute_error(test["y"], pipe.predict(test[FEATURE_COLUMNS]))
    assert met["holdout"]["model_mae"] == pytest.approx(manual)
    assert "SYNTHETIC" in rd.read_text()
    assert not set(split["train_property_ids"]) & set(split["test_property_ids"])


def test_load_records_errors(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"property_id": "a"}\nnot json\n')
    with pytest.raises(SchemaError):
        schema.load_records(p, False)
