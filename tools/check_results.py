#!/usr/bin/env python3
"""Check arithmetic of the published full-text comparison table; no model execution."""
import csv
import math
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "results" / "full-text-comparison.csv"
with path.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
n = 1_881_827_680
for row in rows:
    b = int(row["bytes"])
    assert int(row["text_params"]) == n
    assert math.isclose(float(row["bpw"]), 8*b/n, rel_tol=1e-10)
    assert math.isclose(float(row["reduction_pct"]), 100*(1-b/(2*n)), abs_tol=1e-8)
    for split in ("main", "tail"):
        ppl = float(row[f"{split}_ppl"])
        delta = float(row[f"{split}_dnll"])
        ref = ppl / math.exp(delta)
        # A small recorded REF shift is possible between runs.
        target = 12.29892558 if split == "main" else 10.5371
        assert math.isclose(ref, target, rel_tol=2e-4), (row["condition"], split, ref)
r11 = {r["condition"]: r for r in rows if r["run"] == "R11"}
ref = r11["REF"]
best = r11["r11_int4all_uv_dist"]
for split in ("main", "tail"):
    ratio = float(best[f"{split}_ppl"])/float(ref[f"{split}_ppl"])
    print(f"R11 {split}: PPL increase {(ratio-1)*100:.5f}%")
    assert ratio <= 1.2
assert all(float(r11[k]["main_ppl"]) > 1.2*float(ref["main_ppl"])
           for k in ("r106_800", "r11_850_dist", "r11_900_dist", "r11_950_dist", "r104_int4_all"))
print(f"PASS: {len(rows)} rows; R11 all-INT4+UV is the only compressed R11 row within the main +20% threshold.")
