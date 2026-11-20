"""Write screen/fig8_inputs.csv: the plotted PCA dots of Figure 8 (PDF page 15), one column per
colour/marker group and axis (PDF coordinates in pt, in drawing order), for `rngdetect screen`.
Run from the repository root: python screen/make_inputs.py"""
import csv
from collections import defaultdict
from pathlib import Path

import fitz

HERE = Path(__file__).resolve().parent
page = fitz.open(str(HERE.parent / "sources" / "10.3390--ani16091382.pdf"))[14]
cols = defaultdict(list)
for d in page.get_drawings():
    r = d["rect"]
    if d["type"] in ("f", "fs") and d["fill"] and abs(r.width - 1.7) < 0.15 and abs(r.height - 1.7) < 0.15 \
            and len(d["items"]) in (1, 3, 8):
        panel = "a" if r.x0 < 380 else "b"
        key = (panel, tuple(round(float(v), 2) for v in d["fill"]), len(d["items"]))
        cols[key].append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
names, data = [], []
for (panel, fill, n), pts in sorted(cols.items()):
    for axis in (0, 1):
        names.append(f"fig8{panel}_{'xy'[axis]}_{n}_{int(fill[0]*100)}_{int(fill[1]*100)}_{int(fill[2]*100)}")
        data.append([p[axis] for p in pts])
with open(HERE / "fig8_inputs.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(names)
    for i in range(max(map(len, data))):
        w.writerow([f"{c[i]:.4f}" if i < len(c) else "" for c in data])
print(len(names), "columns;", sorted({len(c) for c in data}), "dots per column")
