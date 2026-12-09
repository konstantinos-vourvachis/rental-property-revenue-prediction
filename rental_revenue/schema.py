"""JSON/JSONL schema validation and flattening of property-month records.

One record = one property in one calendar month (``period_start`` is the first day
of the month).  The prediction is made on ``period_start``, using only the listing
attributes known on that date.  The target is ``observed_revenue``: realized
revenue for that property-month, in ``currency``, over ``revenue_period``.
"""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_FIELD = "observed_revenue"
ID_FIELD = "property_id"
DATE_FIELD = "period_start"

# Fields that are NEVER model inputs.  IDs, labels/metadata, target-derived
# fields (computed from the realized stay data) and anything recorded after
# the prediction date.  Unknown extra keys are also ignored, never used.
EXCLUDED_FIELDS = (
    "property_id",
    "period_start",
    "observed_revenue",
    "currency",
    "revenue_period",
    "data_source",
    "nights_booked",  # target-derived (revenue = nights_booked * price)
    "occupancy_rate",  # target-derived
    "review_count_end_of_period",  # recorded after the prediction date
)

# Fixed amenity vocabulary => stable columns at train and predict time.
AMENITY_VOCAB = (
    "wifi", "kitchen", "pool", "hot_tub", "parking",
    "air_conditioning", "washer", "pet_friendly", "gym", "workspace",
)

NUMERIC_FEATURES = (
    ["bedrooms", "bathrooms", "max_guests", "nightly_price", "minimum_nights",
     "location_latitude", "location_longitude",
     "host_is_superhost", "host_years_hosting",
     "amenities_known", "amenities_count"]
    + [f"amenity_{a}" for a in AMENITY_VOCAB]
)
CATEGORICAL_FEATURES = ["property_type", "location_city", "period_month"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


class SchemaError(ValueError):
    """Raised when input records violate the schema."""


# --------------------------------------------------------------------------- IO
def read_raw(path) -> list:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        out = []
        for n, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SchemaError(f"{path}:{n}: invalid JSON ({exc.msg})") from exc
        return out
    if path.suffix.lower() == ".json":
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SchemaError(f"{path}: invalid JSON ({exc.msg})") from exc
        if isinstance(obj, dict) and isinstance(obj.get("records"), list):
            obj = obj["records"]
        if not isinstance(obj, list):
            raise SchemaError(f"{path}: expected a JSON array or {{'records': [...]}}")
        return obj
    raise SchemaError(f"{path}: unsupported extension (use .json or .jsonl)")


def load_records(path, require_target: bool) -> list:
    """Read and validate records. ``require_target`` for labeled (training) data."""
    records = read_raw(path)
    if not records:
        raise SchemaError(f"{path}: no records")
    errors = []
    seen = set()
    for i, rec in enumerate(records):
        errors += [f"record {i}: {e}" for e in validate_record(rec, require_target)]
        if isinstance(rec, dict) and require_target:
            key = (str(rec.get(ID_FIELD)), rec.get(DATE_FIELD))
            if key in seen:
                errors.append(f"record {i}: duplicate (property_id, period_start) {key}")
            seen.add(key)
        if len(errors) >= 20:
            errors.append("... (stopping after 20 errors)")
            break
    if errors:
        raise SchemaError(f"{path}: schema validation failed:\n  " + "\n  ".join(errors))
    return records


# ------------------------------------------------------------------- validation
def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_num(rec, key, errs, minimum=None, integer=False, maximum=None):
    v = rec.get(key)
    if v is None:
        return
    if not _is_num(v):
        errs.append(f"'{key}' must be a finite number or null, got {v!r}")
    elif integer and float(v) != int(v):
        errs.append(f"'{key}' must be an integer, got {v!r}")
    elif minimum is not None and v < minimum:
        errs.append(f"'{key}' must be >= {minimum}, got {v!r}")
    elif maximum is not None and v > maximum:
        errs.append(f"'{key}' must be <= {maximum}, got {v!r}")


def _check_str(rec, key, errs):
    v = rec.get(key)
    if v is not None and not (isinstance(v, str) and v.strip()):
        errs.append(f"'{key}' must be a non-empty string or null, got {v!r}")


def validate_record(rec, require_target: bool) -> list:
    if not isinstance(rec, dict):
        return [f"record must be an object, got {type(rec).__name__}"]
    errs = []
    pid = rec.get(ID_FIELD)
    if not (isinstance(pid, (str, int)) and not isinstance(pid, bool) and str(pid).strip()):
        errs.append("'property_id' is required (non-empty string or integer)")
    d = rec.get(DATE_FIELD)
    try:
        if not isinstance(d, str):
            raise ValueError
        date.fromisoformat(d)
    except ValueError:
        errs.append("'period_start' is required as an ISO date YYYY-MM-DD")
    if require_target:
        y = rec.get(TARGET_FIELD)
        if not _is_num(y) or y < 0:
            errs.append("'observed_revenue' is required (finite number >= 0)")
        cur = rec.get("currency")
        if not (isinstance(cur, str) and len(cur) == 3 and cur.isupper() and cur.isalpha()):
            errs.append("'currency' is required (ISO 4217 code such as 'USD')")
        if not (isinstance(rec.get("revenue_period"), str) and rec["revenue_period"].strip()):
            errs.append("'revenue_period' is required (e.g. 'month')")
    _check_str(rec, "property_type", errs)
    _check_num(rec, "bedrooms", errs, 0, integer=True)
    _check_num(rec, "bathrooms", errs, 0)
    _check_num(rec, "max_guests", errs, 1, integer=True)
    _check_num(rec, "nightly_price", errs, 0)
    _check_num(rec, "minimum_nights", errs, 1, integer=True)
    loc = rec.get("location")
    if loc is not None:
        if not isinstance(loc, dict):
            errs.append("'location' must be an object or null")
        else:
            _check_str(loc, "city", errs)
            _check_num(loc, "latitude", errs, -90, maximum=90)
            _check_num(loc, "longitude", errs, -180, maximum=180)
    host = rec.get("host")
    if host is not None:
        if not isinstance(host, dict):
            errs.append("'host' must be an object or null")
        else:
            v = host.get("is_superhost")
            if v is not None and not isinstance(v, bool):
                errs.append("'host.is_superhost' must be a boolean or null")
            _check_num(host, "years_hosting", errs, 0)
    am = rec.get("amenities")
    if am is not None and not (isinstance(am, list) and all(isinstance(a, str) for a in am)):
        errs.append("'amenities' must be a list of strings, or null/absent when unknown")
    return errs


# -------------------------------------------------------------------- flattening
def flatten_record(rec: dict) -> dict:
    """Flatten one validated record into model-input features (NaN = unknown).

    Amenities: absent/null => UNKNOWN (amenities_known=0, all amenity features NaN).
    ``[]`` => KNOWN to be empty (amenities_known=1, all amenity features 0).
    """
    nan = np.nan
    loc = rec.get("location") or {}
    host = rec.get("host") or {}

    def num(v):
        return nan if v is None else float(v)

    row = {
        "bedrooms": num(rec.get("bedrooms")),
        "bathrooms": num(rec.get("bathrooms")),
        "max_guests": num(rec.get("max_guests")),
        "nightly_price": num(rec.get("nightly_price")),
        "minimum_nights": num(rec.get("minimum_nights")),
        "location_latitude": num(loc.get("latitude")),
        "location_longitude": num(loc.get("longitude")),
        "host_is_superhost": nan if host.get("is_superhost") is None else float(host["is_superhost"]),
        "host_years_hosting": num(host.get("years_hosting")),
        "property_type": rec.get("property_type") or nan,
        "location_city": loc.get("city") or nan,
        "period_month": rec[DATE_FIELD][5:7],
    }
    am = rec.get("amenities")
    if am is None:
        row["amenities_known"] = 0.0
        row["amenities_count"] = nan
        for a in AMENITY_VOCAB:
            row[f"amenity_{a}"] = nan
    else:
        have = {a.strip().lower() for a in am}
        row["amenities_known"] = 1.0
        row["amenities_count"] = float(len(have))
        for a in AMENITY_VOCAB:
            row[f"amenity_{a}"] = float(a in have)
    return row


def to_frame(records: list) -> pd.DataFrame:
    """Records -> DataFrame with trace columns (property_id, period_start, y) + features."""
    rows = []
    for rec in records:
        r = {
            ID_FIELD: str(rec[ID_FIELD]),
            DATE_FIELD: rec[DATE_FIELD],
            "y": float(rec[TARGET_FIELD]) if rec.get(TARGET_FIELD) is not None else np.nan,
        }
        r.update(flatten_record(rec))
        rows.append(r)
    df = pd.DataFrame(rows)
    for c in NUMERIC_FEATURES:
        df[c] = df[c].astype(float)
    for c in CATEGORICAL_FEATURES:
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df
