"""Compare reported metrics with the seed-0 reference at two decimals."""
import ast
import json
import math
import re
import sys
from pathlib import Path

model = sys.argv[2] if len(sys.argv) > 2 else "llama3_8b"
bits = sys.argv[3] if len(sys.argv) > 3 else "w4a4kv4"
reference = Path(__file__).resolve().parents[1] / "configs" / f"{model}_w4a4kv4.json"
expected = json.loads(reference.read_text())
actual = {}
with Path(sys.argv[1]).open() as log:
    for line in log:
        match = re.search(r"\b(WIKITEXT2|PTB|C4) PPL: ([0-9.]+)", line)
        if match:
            actual[match[1]] = float(match[2])
        if "'acc_avg':" in line:
            actual.update(ast.literal_eval(line[line.index("{"):line.rindex("}") + 1]))

if bits in ("w4a4kv16", "w4a8kv16"):
    missing = [k for k in expected if not math.isfinite(actual.get(k, math.nan))]
    if missing:
        sys.exit(f"Missing or invalid metrics: {missing}")
    print(model, bits)
    for key in expected:
        print(f"{key:18} {actual[key]:10.2f}")
    print(f"Mean PPL: {sum(actual[k] for k in ('WIKITEXT2', 'PTB', 'C4')) / 3:.2f}")
    sys.exit(0)

print(f"{'Metric':18} {'Measured':>10} {'Reference':>10}")
for key, value in expected.items():
    print(f"{key:18} {actual.get(key, float('nan')):10.2f} {value:10.2f}")
if any(actual.get(k) != v for k, v in expected.items()):
    sys.exit(f"Missing or different metrics. Inspect {sys.argv[1]}.")
print("All reported metrics match the reference.")
