"""Deterministic SYNTHETIC demo data.  Not real revenue: results on it prove the
plumbing works, not that the model predicts real rental income.

Revenue = nights_booked x nightly_price x (1 - platform fee), in USD per month.
``nights_booked``, ``occupancy_rate`` (target-derived) and
``review_count_end_of_period`` (recorded after the prediction date) are written
to the records on purpose so that the pipeline must exclude them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import SEED
from .schema import AMENITY_VOCAB

TYPES = {"Apartment": 1.0, "Condo": 1.1, "House": 1.35, "Cabin": 1.2,
         "Villa": 2.0, "Loft": 1.25, "Studio": 0.75, "Treehouse": 1.5}
TYPE_P = [0.28, 0.16, 0.2, 0.1, 0.05, 0.1, 0.1, 0.01]
CITIES = {  # name: (price multiplier, lat, lon)
    "Austin": (1.0, 30.27, -97.74), "Denver": (1.05, 39.74, -104.99),
    "Miami": (1.35, 25.76, -80.19), "Seattle": (1.2, 47.61, -122.33),
    "Nashville": (0.95, 36.16, -86.78),
}
SEASON = np.array([-.10, -.08, 0.0, .03, .06, .12, .16, .14, .05, 0.0, -.05, .04])
PLATFORM_FEE = 0.03


def _property(rng, pid):
    ptype = rng.choice(list(TYPES), p=np.array(TYPE_P) / sum(TYPE_P))
    city = rng.choice(list(CITIES))
    base_bed = {"Studio": 0, "Apartment": 1, "Condo": 2, "Loft": 1, "House": 3,
                "Cabin": 2, "Villa": 5, "Treehouse": 1}[ptype]
    bedrooms = int(max(0, base_bed + rng.integers(-1, 3)))
    bathrooms = float(max(1.0, round(bedrooms * rng.uniform(0.5, 1.0) * 2) / 2))
    n_am = int(rng.integers(0, len(AMENITY_VOCAB) + 1))
    amenities = [str(a) for a in rng.choice(AMENITY_VOCAB, size=n_am, replace=False)]
    return {
        "pid": pid, "ptype": str(ptype), "city": str(city), "bedrooms": bedrooms,
        "bathrooms": bathrooms, "max_guests": int(max(1, bedrooms * 2 + rng.integers(0, 3))),
        "min_nights": int(rng.choice([1, 2, 3, 7], p=[.4, .35, .2, .05])),
        "superhost": bool(rng.random() < 0.3), "years": round(float(rng.uniform(0, 10)), 1),
        "amenities": amenities,
        # unobserved property quality: the reason property-level splitting matters
        "latent": float(rng.normal(0, 0.18)),
    }


def generate(n_properties: int = 300, seed: int = SEED, labeled: bool = True) -> list:
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n_properties):
        p = _property(rng, f"SYN-{i + 1:05d}")
        mult, lat, lon = CITIES[p["city"]]
        base_price = (55 + 42 * p["bedrooms"] + 8 * p["bathrooms"]) * TYPES[p["ptype"]] * mult
        base_price *= 1 + 0.012 * len(p["amenities"]) + 0.05 * ("pool" in p["amenities"])
        base_price *= float(np.exp(p["latent"] * 0.5))
        # which attributes are unknown for this listing (decided once per property)
        am_mode = rng.choice(["known", "unknown", "null"], p=[.85, .09, .06])
        miss = {k: rng.random() < q for k, q in
                dict(bath=.05, host=.08, minn=.05, loc=.06, ptype=.02).items()}
        months = np.sort(rng.choice(12, size=int(rng.integers(4, 13)), replace=False))
        for m in months:
            price = base_price * (1 + 0.5 * SEASON[m]) * float(rng.normal(1, 0.03))
            occ = (0.55 + SEASON[m] + 0.07 * p["superhost"] + 0.015 * len(p["amenities"])
                   - 0.0008 * max(0.0, price - 150) + p["latent"] + rng.normal(0, 0.06))
            occ = float(np.clip(occ, 0.02, 0.98))
            nights = int(round(occ * 30))
            rec = {
                "property_id": p["pid"], "period_start": f"2024-{m + 1:02d}-01",
                "property_type": None if miss["ptype"] else p["ptype"],
                "bedrooms": p["bedrooms"], "bathrooms": None if miss["bath"] else p["bathrooms"],
                "max_guests": p["max_guests"], "nightly_price": round(price, 2),
                "minimum_nights": None if miss["minn"] else p["min_nights"],
                "location": ({"city": p["city"]} if miss["loc"] else
                             {"city": p["city"], "latitude": round(lat + float(rng.normal(0, .05)), 4),
                              "longitude": round(lon + float(rng.normal(0, .05)), 4)}),
                "host": None if miss["host"] else {"is_superhost": p["superhost"], "years_hosting": p["years"]},
                "data_source": "synthetic",
                # leakage fields (must be excluded by the pipeline):
                "nights_booked": nights, "occupancy_rate": round(nights / 30, 4),
                "review_count_end_of_period": int(nights * rng.integers(1, 4) // 3),
            }
            if am_mode == "known":
                rec["amenities"] = p["amenities"]
            elif am_mode == "null":
                rec["amenities"] = None
            # am_mode == "unknown": key absent
            if labeled:
                rec["currency"] = "USD"
                rec["revenue_period"] = "month"
                rec["observed_revenue"] = round(nights * price * (1 - PLATFORM_FEE), 2)
            else:
                for k in ("nights_booked", "occupancy_rate", "review_count_end_of_period"):
                    del rec[k]
            records.append(rec)
    return records


def write_jsonl(records: list, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, sort_keys=False) + "\n")
