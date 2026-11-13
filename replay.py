"""Regenerate the Cement and Biomedical waste ash columns of Table 4 ("External validation
results") of George et al., PLOS One 2026, e0343424, with NumPy's legacy generator, seed 42.

    np.random.seed(42)
    cement = np.random.uniform(200, 500, 10)    # stream positions 0-9
    bmwa   = np.random.uniform(0, 100, 10)      # stream positions 10-19

Every printed cell is compared with the generated value cut off (truncated) at the number of
decimals the cell prints. Writes compare.csv and exits non-zero on any mismatch.
"""

import csv
import sys
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, Decimal
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CEMENT, BMWA = "Cement (kg/m3)", "Biomedical waste ash (kg/m3)"

# --- the recipe: one seed, two calls in order ---------------------------------------------
np.random.seed(42)
gen = {
    CEMENT: np.random.uniform(200, 500, 10),
    BMWA: np.random.uniform(0, 100, 10),
}

# the same stream written as value = low + (high - low) * u, u = random_sample()
u = np.random.RandomState(42).random_sample(20)
assert np.array_equal(gen[CEMENT], 200 + 300 * u[:10]) and np.array_equal(gen[BMWA], 100 * u[10:20])


def cut(x, text, mode):
    """x at the printed number of decimals of `text` (truncated, or rounded half-even)."""
    step = Decimal(1).scaleb(-len(text.split(".")[1])) if "." in text else Decimal(1)
    return Decimal(repr(float(x))).quantize(step, rounding=mode)


rows = list(csv.DictReader(open(HERE / "table4_external_validation.csv", encoding="utf-8")))
out, ok, n, n_round = [], 0, 0, 0
for i, r in enumerate(rows):
    rec = {"row": r["row"]}
    for col in (CEMENT, BMWA):
        text, g = r[col], float(gen[col][i])
        good = cut(g, text, ROUND_DOWN) == Decimal(text)
        ok += good
        n += 1
        n_round += cut(g, text, ROUND_HALF_EVEN) == Decimal(text)
        d = float(text) - g
        rec[f"{col}_published"] = text
        rec[f"{col}_generated"] = repr(g)
        rec[f"{col}_diff"] = "0" if d == 0 else f"{d:.2e}"
        if not good:
            print(f"MISMATCH row {r['row']} {col}: published {text}, generated {g!r}")
    out.append(rec)

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

for col in (CEMENT, BMWA):
    lo, hi = ("200", "500") if col == CEMENT else ("0", "100")
    print(f"{col}: np.random.uniform({lo}, {hi}, 10); printed value = generated value truncated "
          f"at the printed decimals")
print(f"(rounding instead of truncating would reproduce {n_round} of {n} cells)")
print(f"{ok} of {n} Table 4 cells reproduced (Cement and Biomedical waste ash, 10 rows each).")
sys.exit(0 if ok == n else 1)
