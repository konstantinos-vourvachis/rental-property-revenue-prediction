"""Batch prediction: loads the saved pipeline, never retrains."""
from __future__ import annotations

import json
from pathlib import Path

import joblib

from .schema import FEATURE_COLUMNS, SchemaError, load_records, to_frame


def predict_file(model_dir, input_path, output_path) -> list:
    d = Path(model_dir)
    meta = json.loads((d / "model_meta.json").read_text())
    pipe = joblib.load(d / "model.joblib")
    records = load_records(input_path, require_target=False)

    for i, r in enumerate(records):
        for key in ("currency", "revenue_period"):
            if r.get(key) not in (None, meta[key]):
                raise SchemaError(f"record {i}: {key}={r[key]!r} but the model was trained on {meta[key]!r}")

    frame = to_frame(records)  # row order == input order
    preds = pipe.predict(frame[FEATURE_COLUMNS])
    out = []
    for i, (rec, p) in enumerate(zip(records, preds)):
        out.append({
            "input_index": i,
            "property_id": rec["property_id"],  # original value/type preserved
            "period_start": rec["period_start"],
            "predicted_revenue": round(float(p), 2),
            "currency": meta["currency"],
            "revenue_period": meta["revenue_period"],
            "model": meta["selected_name"],
            "trained_on": "synthetic" if meta["synthetic"] else "real",
        })
    op = Path(output_path)
    op.parent.mkdir(parents=True, exist_ok=True)
    with op.open("w", encoding="utf-8") as fh:
        for o in out:
            fh.write(json.dumps(o) + "\n")
    return out
