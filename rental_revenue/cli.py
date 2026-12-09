"""Command line: generate-demo | train | evaluate | predict."""
from __future__ import annotations

import argparse
import json
import sys

from . import SEED


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rental_revenue", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate-demo", help="write deterministic SYNTHETIC labeled JSONL")
    g.add_argument("--output", required=True)
    g.add_argument("--properties", type=int, default=300)
    g.add_argument("--seed", type=int, default=SEED)

    t = sub.add_parser("train", help="holdout split, tune, select, save pipelines")
    t.add_argument("--data", required=True, help="labeled .json/.jsonl")
    t.add_argument("--model-dir", default="artifacts")
    t.add_argument("--seed", type=int, default=SEED)
    t.add_argument("--test-size", type=float, default=0.2)
    t.add_argument("--folds", type=int, default=5)

    e = sub.add_parser("evaluate", help="held-out evaluation + report")
    e.add_argument("--data", required=True)
    e.add_argument("--model-dir", default="artifacts")
    e.add_argument("--metrics", default="reports/metrics.json")
    e.add_argument("--report", default="reports/evaluation_report.md")
    e.add_argument("--readme", default=None, help="README to update between RESULTS markers")

    p = sub.add_parser("predict", help="estimate revenue for unlabeled JSONL (no retraining)")
    p.add_argument("--model-dir", default="artifacts")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)

    a = ap.parse_args(argv)
    try:
        if a.cmd == "generate-demo":
            from .synthetic import generate, write_jsonl
            recs = generate(a.properties, a.seed)
            write_jsonl(recs, a.output)
            print(f"wrote {len(recs)} SYNTHETIC records ({a.properties} properties) to {a.output}")
        elif a.cmd == "train":
            from .train import train
            r = train(a.data, a.model_dir, a.seed, a.test_size, a.folds)
            cv = r["cv"]["estimators"]
            print(f"selected: {r['meta']['selected_name']}")
            for k, v in cv.items():
                print(f"  CV MAE {k:14s} {v['mae']:.2f}  {v['best_params']}")
            print(f"saved pipelines to {a.model_dir}/")
        elif a.cmd == "evaluate":
            from .evaluate import evaluate, explain_sentence, write_report
            m = evaluate(a.data, a.model_dir, a.metrics)
            write_report(a.metrics, a.report, a.readme)
            print(json.dumps(m["holdout"], indent=2))
            print(explain_sentence(m))
            print(f"wrote {a.metrics} and {a.report}" + (f" and updated {a.readme}" if a.readme else ""))
        elif a.cmd == "predict":
            from .predict import predict_file
            out = predict_file(a.model_dir, a.input, a.output)
            print(f"wrote {len(out)} predictions to {a.output}")
    except (ValueError, FileNotFoundError, RuntimeError) as exc:  # SchemaError is a ValueError
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
