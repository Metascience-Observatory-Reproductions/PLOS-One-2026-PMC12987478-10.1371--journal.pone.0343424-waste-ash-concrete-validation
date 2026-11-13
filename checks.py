"""Consistency checks on Table 4 ("External validation results") that need no generator.

Compares Table 4 with the paper's training dataset, the S1 File `pone.0343424.s001.xlsx`
("Biomedical waste ash dataset 600"). If the workbook is in sources/ (download it from the PMC Open
Access bucket, see README), the S1 statistics are computed from it and checked against the
values recorded below; otherwise the recorded values are used.
"""

import csv
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
XLSX = HERE / "sources" / "pone.0343424.s001.xlsx"

t4 = list(csv.DictReader(open(HERE / "table4_external_validation.csv", encoding="utf-8")))
col = lambda name: np.array([float(r[name]) for r in t4])
cem, ash = col("Cement (kg/m3)"), col("Biomedical waste ash (kg/m3)")
fine, coarse = col("Fine aggregate (kg/m3)"), col("Coarse aggregate (kg/m3)")
cs, ts, fs = col("Predicted CS (28 days) (MPa)"), col("Predicted TS (28 days) (MPa)"), col("Predicted FS (28 days) (MPa)")

# S1 statistics used below, as computed from the workbook (rounded as printed)
RECORDED = {
    "rows": 600, "cement_min": 310.99, "cement_max": 381.64, "ash_min": 2.0, "ash_max": 50.54,
    "fine": [636.0], "coarse": [1147.0], "r_pct_cement": -0.93, "r_pct_ash": 0.96,
    "r_cement_ash": -0.87, "r_cement_cs28": 0.85, "cs28_min": 30.56, "cs28_max": 38.55,
}


def read_s1(path):
    """Minimal .xlsx reader (stdlib only): first sheet as a list of rows."""
    z = zipfile.ZipFile(path)
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
    rows = []
    for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(f"{{{ns['m']}}}row"):
        cells = {}
        for c in row.findall("m:c", ns):
            v = c.find("m:v", ns)
            if v is None:
                continue
            j = 0
            for ch in re.match(r"[A-Z]+", c.get("r")).group():
                j = j * 26 + ord(ch) - 64
            cells[j - 1] = shared[int(v.text)] if c.get("t") == "s" else float(v.text)
        rows.append([cells.get(j) for j in range(max(cells) + 1)])
    return rows


s1 = dict(RECORDED)
if XLSX.exists():
    rows = read_s1(XLSX)
    head, data = rows[0], np.array(rows[1:], dtype=float)
    S = lambda name: data[:, head.index(name)]
    pct, c1, a1 = S("Biomedical waste ash(%)"), S("Cement(kg/m3)"), S("Biomedical waste ash(kg/m3)")
    cs28 = S("Compressive strength (28 days)(MPa)")
    r = lambda x, y: round(float(np.corrcoef(x, y)[0, 1]), 2)
    s1 = {"rows": len(data), "cement_min": c1.min(), "cement_max": c1.max(), "ash_min": a1.min(),
          "ash_max": a1.max(), "fine": sorted(set(S("Fine aggregate(kg/m3)"))),
          "coarse": sorted(set(S("Coarse aggregate(kg/m3)"))), "r_pct_cement": r(pct, c1),
          "r_pct_ash": r(pct, a1), "r_cement_ash": r(c1, a1), "r_cement_cs28": r(c1, cs28),
          "cs28_min": cs28.min(), "cs28_max": cs28.max()}
    assert all(np.allclose(s1[k], RECORDED[k]) for k in RECORDED), "S1 differs from the recorded values"
    print(f"S1 statistics computed from {XLSX.name} ({s1['rows']} rows); they equal the recorded values.\n")
else:
    print(f"{XLSX.name} not in sources/; using the recorded S1 statistics.\n")

print("1. Table 4 inputs against the range of the training dataset (S1 File)")
print(f"   Cement: Table 4 {cem.min():.2f}-{cem.max():.2f}; S1 {s1['cement_min']:.2f}-{s1['cement_max']:.2f} kg/m3. "
      f"{np.sum((cem < s1['cement_min']) | (cem > s1['cement_max']))} of 10 rows outside "
      f"({np.sum(cem < s1['cement_min'])} below, {np.sum(cem > s1['cement_max'])} above).")
print(f"   BMWA:   Table 4 {ash.min():.2f}-{ash.max():.2f}; S1 {s1['ash_min']:.2f}-{s1['ash_max']:.2f} kg/m3. "
      f"{np.sum((ash < s1['ash_min']) | (ash > s1['ash_max']))} of 10 rows outside (all above).")
both = np.sum((cem >= s1['cement_min']) & (cem <= s1['cement_max']) & (ash >= s1['ash_min']) & (ash <= s1['ash_max']))
print(f"   Rows with both inputs inside the S1 range: {both} of 10.")

print("\n2. Fine and coarse aggregate")
u = lambda v: [int(x) for x in sorted(set(v))]
print(f"   Table 4: fine {u(fine)}, coarse {u(coarse)} in all 10 rows; "
      f"S1: fine {u(s1['fine'])}, coarse {u(s1['coarse'])} in all {s1['rows']} rows.")

print("\n3. Cement-BMWA relationship")
print(f"   Table 4: r(cement, BMWA kg/m3) = {np.corrcoef(cem, ash)[0, 1]:+.2f}.")
print(f"   S1: r(cement, BMWA kg/m3) = {s1['r_cement_ash']:+.2f}; r(BMWA %, cement) = {s1['r_pct_cement']:+.2f}; "
      f"r(BMWA %, BMWA kg/m3) = {s1['r_pct_ash']:+.2f} (the paper reports -0.93 and 0.96).")
print("\n4. Predicted strengths against the inputs")
print(f"   Predicted CS: mean {cs.mean():.4f} MPa (the text says 'approximately 31.84 MPa'), "
      f"range {cs.min():.5f}-{cs.max():.5f} (spread {cs.max() - cs.min():.3f} MPa).")
for name, y in (("CS", cs), ("TS", ts), ("FS", fs)):
    X = np.c_[np.ones(10), cem, ash]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    print(f"   Predicted {name}: r with cement {np.corrcoef(cem, y)[0, 1]:+.3f}, with BMWA {np.corrcoef(ash, y)[0, 1]:+.3f}; "
          f"linear fit on (cement, BMWA) max residual {np.abs(y - X @ coef).max():.5f} MPa.")
print(f"   S1: r(cement, CS 28 days) = {s1['r_cement_cs28']:+.2f}; CS 28 days range "
      f"{s1['cs28_min']:.2f}-{s1['cs28_max']:.2f} MPa.")

print("\n5. Printed precision of the two reproduced columns")
for name in ("Cement (kg/m3)", "Biomedical waste ash (kg/m3)"):
    texts = [r[name] for r in t4]
    dec = [len(s.split(".")[1]) for s in texts]
    sig = [len(s.replace(".", "").lstrip("0")) for s in texts]
    print(f"   {name}: decimals printed {sorted(set(dec))}, significant digits {sorted(set(sig))}; "
          f"cells ending in a printed trailing zero: {[s for s in texts if s.endswith('0')]}.")
