"""Held-out evaluation and report generation (the report is rendered from metrics.json)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
from sklearn.metrics import mean_absolute_error

from .schema import FEATURE_COLUMNS, ID_FIELD, load_records, to_frame
from .train import NAMES

README_START, README_END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def improvement(baseline_mae: float, model_mae: float):
    """(signed MAE reduction, % improvement or None when baseline MAE is 0)."""
    red = baseline_mae - model_mae
    pct = None if baseline_mae == 0 else 100.0 * red / baseline_mae
    return red, pct


def segment_table(df, y_true, p_base, p_model, column="property_type") -> list:
    seg = df[column].fillna("(missing)").to_numpy()
    rows = []
    for s in sorted(set(seg)):
        m = seg == s
        rows.append({
            "segment": str(s), "records": int(m.sum()),
            "properties": int(df.loc[m, ID_FIELD].nunique()),
            "baseline_mae": float(mean_absolute_error(y_true[m], p_base[m])),
            "model_mae": float(mean_absolute_error(y_true[m], p_model[m])),
        })
    return sorted(rows, key=lambda r: (-r["records"], r["segment"]))


def evaluate(data_path, model_dir, metrics_path) -> dict:
    d = Path(model_dir)
    meta = json.loads((d / "model_meta.json").read_text())
    split = json.loads((d / "split.json").read_text())
    cv = json.loads((d / "cv_results.json").read_text())
    model, baseline = joblib.load(d / "model.joblib"), joblib.load(d / "baseline.joblib")

    frame = to_frame(load_records(data_path, require_target=True))
    test = frame[frame[ID_FIELD].isin(split["test_property_ids"])].reset_index(drop=True)
    if set(split["train_property_ids"]) & set(test[ID_FIELD]):
        raise RuntimeError("train/test property leakage")
    if len(test) != split["counts"]["test"]["records"]:
        raise RuntimeError("data file does not match the split recorded at training time")

    X, y = test[FEATURE_COLUMNS], test["y"].to_numpy()
    p_model, p_base = model.predict(X), baseline.predict(X)  # identical held-out records
    b, m = float(mean_absolute_error(y, p_base)), float(mean_absolute_error(y, p_model))
    red, pct = improvement(b, m)

    metrics = {
        "dataset": {k: meta[k] for k in ("data_source", "synthetic", "currency", "revenue_period")}
        | {"data_file": str(data_path), "task": meta["task"], "seed": meta["seed"]},
        "splits": {**split["counts"], "cv_folds": split["folds"]},
        "cv": {"n_folds": cv["n_folds"], "estimators": cv["estimators"]},
        "selected": meta["selected"],
        "holdout": {"baseline_mae": b, "model_mae": m, "signed_mae_reduction": red,
                    "pct_improvement": pct, **split["counts"]["test"]},
        "segments": {"property_type": segment_table(test, y, p_base, p_model)},
        "weighting": "record",
    }
    p = Path(metrics_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(metrics, indent=2))
    return metrics


# ----------------------------------------------------------------- rendering
def _money(v, cur):
    return f"{v:,.2f} {cur}"


def _pct(p):
    return "undefined (baseline MAE is 0)" if p is None else f"{p:+.2f}%"


def _label(m):
    return "SYNTHETIC data" if m["dataset"]["synthetic"] else "real data"


def render_results_table(m: dict) -> str:
    cur, ds, h = m["dataset"]["currency"], m["dataset"], m["holdout"]
    tag = "SYNTHETIC" if ds["synthetic"] else "real"
    sel = NAMES[m["selected"]]
    cv = m["cv"]["estimators"]
    lines = [
        f"_Results on **{tag}** data ({ds['data_source']}); {cur} per {ds['revenue_period']}. "
        "Generated from `reports/metrics.json` by `evaluate`._", "",
        f"| Estimator | CV MAE ({m['cv']['n_folds']}-fold GroupKFold, train only) | Held-out MAE | Signed MAE reduction | % improvement |",
        "|---|---:|---:|---:|---:|",
        f"| {NAMES['baseline']} (baseline) | {cv['baseline']['mae']:,.2f} | {h['baseline_mae']:,.2f} | – | – |",
    ]
    for k in ("ridge", "random_forest"):
        if k == m["selected"]:
            lines.append(f"| **{NAMES[k]}** (selected) | {cv[k]['mae']:,.2f} | {h['model_mae']:,.2f} "
                         f"| {h['signed_mae_reduction']:+,.2f} | {_pct(h['pct_improvement'])} |")
        else:
            lines.append(f"| {NAMES[k]} (not selected) | {cv[k]['mae']:,.2f} | not evaluated | – | – |")
    lines += ["", f"Held-out set: {h['records']} records / {h['properties']} properties. "
              f"Selected model: {sel}."]
    return "\n".join(lines)


def explain_sentence(m: dict) -> str:
    cur, per = m["dataset"]["currency"], m["dataset"]["revenue_period"]
    h = m["holdout"]
    s = (f"On properties it had never seen, the {NAMES[m['selected']]} estimate of one property's "
         f"{per}ly revenue was off by {h['model_mae']:,.2f} {cur} on average, versus "
         f"{h['baseline_mae']:,.2f} {cur} for always guessing the training median")
    if m["dataset"]["synthetic"]:
        s += " (synthetic data, so this says nothing about real rental income)"
    return s + "."


def render_report(m: dict) -> str:
    ds, sp, h, cur = m["dataset"], m["splits"], m["holdout"], m["dataset"]["currency"]
    cv = m["cv"]["estimators"]
    L = [f"# Evaluation report ({_label(m).upper()})", ""]
    if ds["synthetic"]:
        L += ["> **All numbers below come from deterministic SYNTHETIC data.** They validate the "
              "pipeline, not real-world accuracy.", ""]
    L += ["## Task and data", "",
          f"- Task: {ds['task']}. One record = one property in one calendar month; the prediction "
          "is made on the first day of the month (`period_start`) from listing attributes known then.",
          f"- Target: `observed_revenue`, realized revenue for that property-month, "
          f"currency **{cur}**, period **{ds['revenue_period']}**.",
          f"- Source: {ds['data_source']} (`{ds['data_file']}`); seed {ds['seed']}.",
          "- Excluded from model inputs: IDs, dates (only calendar month is used), target-derived "
          "fields (`nights_booked`, `occupancy_rate`) and post-date fields (`review_count_end_of_period`).",
          "", "| Split | Records | Properties |", "|---|---:|---:|"]
    for k in ("all", "train", "test"):
        L.append(f"| {k} | {sp[k]['records']} | {sp[k]['properties']} |")
    L += ["", "CV folds (GroupKFold on property ID, inside the training split):", "",
          "| Fold | Train records / properties | Validation records / properties |", "|---:|---:|---:|"]
    for i, f in enumerate(sp["cv_folds"], 1):
        L.append(f"| {i} | {f['train']['records']} / {f['train']['properties']} | "
                 f"{f['validation']['records']} / {f['validation']['properties']} |")
    L += ["", "## Cross-validation (training split only)", "",
          "MAE is mean of per-fold MAEs (positive error magnitude, in " + cur + "). The baseline is "
          "re-fit on each training fold and scored on the same validation folds as the learned models.", "",
          "| Estimator | CV MAE | Per-fold MAE | Best params |", "|---|---:|---|---|"]
    for k in ("baseline", "ridge", "random_forest"):
        e = cv[k]
        L.append(f"| {NAMES[k]} | {e['mae']:,.2f} | {', '.join(f'{x:,.0f}' for x in e['fold_maes'])} "
                 f"| `{json.dumps(e['best_params'])}` |")
    L += ["", f"Selected (lowest CV MAE among learned models): **{NAMES[m['selected']]}**, refit on the "
          "full training split.", "", "## Held-out results", "",
          "| Estimator | Held-out MAE |", "|---|---:|",
          f"| {NAMES['baseline']} | {_money(h['baseline_mae'], cur)} |",
          f"| {NAMES[m['selected']]} | {_money(h['model_mae'], cur)} |", "",
          f"- Signed MAE reduction (baseline − model): **{h['signed_mae_reduction']:+,.2f} {cur}**",
          f"- Percentage improvement: **{_pct(h['pct_improvement'])}**",
          f"- Held-out records: {h['records']}; properties: {h['properties']}.",
          "", "Both rows are scored on the identical held-out records. A negative reduction would mean "
          "the baseline won; it is reported as-is.", "",
          "**Weighting:** each *record* (property-month) has equal weight in every MAE here; "
          "properties with more months contribute more. Properties are not equally weighted.", "",
          f"**In plain words:** {explain_sentence(m)}", "",
          "## Held-out MAE by property type", "",
          "| Property type | Records | Properties | Baseline MAE | Model MAE |", "|---|---:|---:|---:|---:|"]
    for r in m["segments"]["property_type"]:
        L.append(f"| {r['segment']} | {r['records']} | {r['properties']} | "
                 f"{r['baseline_mae']:,.2f} | {r['model_mae']:,.2f} |")
    L += ["", "Small segments (few records/properties) are noisy; do not over-read them.", ""]
    return "\n".join(L)


def write_report(metrics_path, report_path, readme_path=None) -> None:
    m = json.loads(Path(metrics_path).read_text())
    rp = Path(report_path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(render_report(m))
    if readme_path:
        rd = Path(readme_path)
        text = rd.read_text()
        if README_START not in text or README_END not in text:
            raise ValueError(f"{rd} lacks {README_START} / {README_END} markers")
        head, rest = text.split(README_START, 1)
        _, tail = rest.split(README_END, 1)
        rd.write_text(f"{head}{README_START}\n{render_results_table(m)}\n{README_END}{tail}")
