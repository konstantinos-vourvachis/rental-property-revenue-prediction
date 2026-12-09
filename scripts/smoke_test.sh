#!/usr/bin/env bash
# End-to-end smoke run on a small SYNTHETIC dataset, written to a temp dir.
set -euo pipefail
cd "$(dirname "$0")/.."
T="$(mktemp -d)"
python -m rental_revenue generate-demo --output "$T/data.jsonl" --properties 120
python -m rental_revenue train --data "$T/data.jsonl" --model-dir "$T/model"
python -m rental_revenue evaluate --data "$T/data.jsonl" --model-dir "$T/model" \
  --metrics "$T/metrics.json" --report "$T/report.md"
python -m rental_revenue predict --model-dir "$T/model" --input examples/new_properties.jsonl \
  --output "$T/pred.jsonl"
python - "$T" <<'PY'
import json, sys
t = sys.argv[1]
m = json.load(open(f"{t}/metrics.json"))
assert m["dataset"]["synthetic"] is True and "SYNTHETIC" in open(f"{t}/report.md").read()
ins = [json.loads(l) for l in open("examples/new_properties.jsonl")]
out = [json.loads(l) for l in open(f"{t}/pred.jsonl")]
assert [o["property_id"] for o in out] == [i["property_id"] for i in ins]
assert all(o["currency"] == "USD" and o["revenue_period"] == "month" for o in out)
print("smoke OK: held-out", m["holdout"]["model_mae"], "vs baseline", m["holdout"]["baseline_mae"])
PY
