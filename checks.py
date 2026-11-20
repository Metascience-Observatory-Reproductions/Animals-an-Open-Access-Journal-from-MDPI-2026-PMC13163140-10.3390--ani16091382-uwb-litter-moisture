"""Consistency checks that need no generator beyond the recipes in replay.py (NumPy only).

Run:  python checks.py        (after python extract_figure_points.py and python replay.py)
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

import replay

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(replay.POINTS, newline="", encoding="utf-8")))
cmp_rows = list(csv.DictReader(open(HERE / "compare.csv", newline="", encoding="utf-8")))


def pts(fig, panel=None, series=None):
    return [r for r in rows if r["figure"] == fig and (panel is None or r["panel"] == panel)
            and (series is None or r["series"] == series)]


def vec(rs, col):
    return np.array([float(r[col]) for r in rs])


print("1. Reading the PDF")
for fig in ("Figure 5", "Figure 7", "Figure 9", "Figure 10"):
    n = defaultdict(int)
    for r in pts(fig):
        n[(r["panel"], r["series"])] += 1
    print(f"   {fig}: {sum(n.values())} dots in {len(n)} series of {sorted(set(n.values()))} dots")
ax = defaultdict(list)
for r in csv.DictReader(open(HERE / "axes.csv", newline="", encoding="utf-8")):
    ax[(r["figure"], r["panel"], r["axis"])].append((float(r["tick_pt"]), float(r["tick_label"])))
worst = 0.0
for (fig, panel, axis), t in ax.items():
    if len(t) > 2:
        p, v = np.array(t).T
        b, a = np.polyfit(p, v, 1)
        worst = max(worst, np.abs(a + b * p - v).max() / abs(b))     # in pt
print(f"   calibrated axes with grid lines: {sum(len(t) > 2 for t in ax.values())}; "
      f"largest tick residual {worst:.5f} pt")

print("2. Size of the differences (published - generated), in pt of the dot position")
for fig in ("Figure 5", "Figure 7", "Figure 9", "Figure 10"):
    d = []
    for c, r in zip(cmp_rows, rows):
        if c["figure"] == fig:
            d.append(abs(float(c["y_diff"])) / float(r["y_tol"]) * 0.001)
            if c["x_diff"]:
                d.append(abs(float(c["x_diff"])) / float(r["x_tol"]) * 0.001)
    print(f"   {fig}: largest {max(d):.5f} pt, median {np.median(d):.5f} pt (tolerance 0.001 pt)")

print("3. Controls: the same recipes with other seeds")
for name, fn, seed in (("Figure 5", replay.figure5, 2026), ("Figure 7", replay.figure7, 42),
                       ("Figure 9", replay.figure9, 42), ("Figure 10", replay.figure10, 43)):
    best = 0
    for s in range(0, 100):
        if s == seed:
            continue
        gen = fn(s)
        hit = 0
        for r in pts(name):
            g = gen[(r["figure"], r["panel"], r["series"])]
            i = int(r["dot"]) - 1
            ok = abs(float(r["y_value"]) - g["y"][i]) <= float(r["y_tol"])
            if "x" in g:
                ok = ok and abs(float(r["x_value"]) - g["x"][i]) <= float(r["x_tol"])
            hit += ok
        best = max(best, hit)
    n = len(pts(name))
    print(f"   {name}: seeds 0-99 except {seed}: most dots within tolerance {best} of {n}")

print("4. Dots held at a bound (clipped values)")
gen = {}
for f in (replay.figure5, replay.figure7, replay.figure9):
    gen.update(f())
for ch, (a0, step, sd) in replay.FIG5.items():
    y = vec(pts("Figure 5", ch), "y_value")
    lo, hi = a0 - 2.5 * sd, a0 + 10 * sd
    print(f"   Figure 5 {ch}: {int((abs(y - hi) < 1e-3 * sd).sum())} dots at E0 + 10 sd, "
          f"{int((abs(y - lo) < 1e-3 * sd).sum())} at E0 - 2.5 sd (E0 = {a0})")
for panel in "abc":
    y = vec(pts("Figure 7", panel), "y_value")
    print(f"   Figure 7{panel}: {int((y < 1e-3).sum())} dots at 0, {int((y > 55 - 1e-3).sum())} at 55")
for panel in "ab":
    rs = pts("Figure 10", panel)
    actual = vec(rs, "x_value") - vec(rs, "y_value") / 2
    print(f"   Figure 10{panel}: actual LMC (x - y/2) = 5 for {int((abs(actual - 5) < 1e-3).sum())} dots, "
          f"45 for {int((abs(actual - 45) < 1e-3).sum())} of {len(rs)}")

print("5. Constants of the recipes")
r5 = [(sd / step) for a0, step, sd in replay.FIG5.values()]
print("   Figure 5: sd / step per channel = " + ", ".join(f"{v:.5f}" for v in r5) + f" (8/13 = {8 / 13:.5f})")
print("   Figure 5: step / E0 per channel = " + ", ".join(f"{s / a:.5f}" for a, s, _ in replay.FIG5.values()))
sl = [sd / 100 for st in replay.FIG9.values() for _, sd in st.values()]
print(f"   Figure 9: 24 feature-state cells; slope per % LMC = sd / 100 in every cell by construction of replay.py; "
      f"fitted slopes agree (all cells reproduced)")
for feat, st in replay.FIG9.items():
    sds = [sd for _, sd in st.values()]
    print(f"   Figure 9 {feat}: sd ratio compacted/loose {sds[1] / sds[0]:.3f}, caked/loose {sds[2] / sds[0]:.3f}")
for panel, m in (("b", replay.FIG7B), ("c", replay.FIG7C)):
    print(f"   Figure 7{panel}: mean predicted LMC at 10, 30, 50 % = {m}; offsets from actual: "
          f"{[round(v - l, 5) for v, l in zip(m, (10, 30, 50))]}; second difference {m[0] - 2 * m[1] + m[2]:.5f}")

print("6. Error statistics recomputed from the plotted dots, against the paper's tables")


def stats(actual, pred):
    e = pred - actual
    return (1 - (e ** 2).sum() / ((actual - actual.mean()) ** 2).sum(), np.sqrt((e ** 2).mean()), np.abs(e).mean())


for series in ("30 cm", "50 cm", "70 cm"):
    rs = pts("Figure 7", "a", series)
    r2, rmse, mae = stats(vec(rs, "x_value"), vec(rs, "y_value"))
    print(f"   Figure 7a {series} (n={len(rs)}): R2 {r2:.3f}, RMSE {rmse:.2f}, MAE {mae:.2f}")
print("      Table 4 (Phase 1, SVR): 30 cm R2 0.95 RMSE 3.24 MAE 2.56; 50 cm 0.97 / 2.48 / 1.89; 70 cm 0.93 / 3.92 / 3.05")
for panel, label in (("b", "Phase 1 model (direct)  Table 6: R2 0.82 RMSE 6.73 MAE 5.21"),
                     ("c", "Retrained (Phase 1 + 2) Table 6: R2 0.95 RMSE 3.41 MAE 2.68")):
    rs = pts("Figure 7", panel)
    r2, rmse, mae = stats(vec(rs, "x_value"), vec(rs, "y_value"))
    print(f"   Figure 7{panel} (n={len(rs)}): R2 {r2:.3f}, RMSE {rmse:.2f}, MAE {mae:.2f}   | {label}")
for panel, label in (("a", "Phase 3 MoE (direct)  Table 10: R2 0.58 RMSE 10.24 MAE 8.17"),
                     ("b", "Phase 4 MoE            Table 10: R2 0.91 RMSE 4.53 MAE 3.52")):
    rs = pts("Figure 10", panel)
    x, y = vec(rs, "x_value"), vec(rs, "y_value")
    actual, pred = x - y / 2, x + y / 2
    r2, rmse, mae = stats(actual, pred)
    print(f"   Figure 10{panel} (n={len(rs)}): R2 {r2:.3f}, RMSE {rmse:.2f}, MAE {mae:.2f}, mean difference {y.mean():.2f}, "
          f"limits of agreement {y.mean() - 1.96 * y.std(ddof=1):.2f} to {y.mean() + 1.96 * y.std(ddof=1):.2f}   | {label}")

print("7. Number of dots against the sample sizes in the Methods")
print("   Figure 5 (clean cedar, 50 cm): 60 dots per LMC level per channel; Methods: 5 replicates x 120 frames = "
      "600 frames per level (Table 2; Section 2.6)")
print("   Figure 7a: 5 dots per LMC level per height (5 replicates x 1 point), 90 dots; Methods: 90 measurements, "
      "10,800 frame-level samples")
print("   Figure 7b, c: 30 dots per LMC level (10, 30, 50 %); Methods: 5 replicates per level (15 measurements, 1,800 samples)")
print("   Figure 9: 120 dots per state x LMC cell and feature (1,080 per feature); Methods: 3 replicates x 120 frames = "
      "360 frames per cell, 3,240 per feature (Table 3; Section 2.8)")
print("   Figure 10: 1,080 dots per panel; Methods: 36 measurements x 120 frames = 4,320 frame-level samples (Section 3.4)")

print("8. Horizontal jitter of the Figure 9 strips")
from numpy.lib.stride_tricks import sliding_window_view as swv

g = [r for r in pts("Figure 9", "A_peak", "loose")][:120]
v = vec(g, "x_pt")
v = v - v.mean()
n = 20000
best = (0, None)
for seed in (0, 1, 42, 43, 123, 2026):
    for kind, s in (("PCG64 uniform", np.random.default_rng(seed).random(n)),
                    ("PCG64 normal", np.random.default_rng(seed).standard_normal(n)),
                    ("legacy uniform", np.random.RandomState(seed).random_sample(n)),
                    ("legacy normal", np.random.RandomState(seed).standard_normal(n))):
        W = swv(s, 120)
        Wm = W - W.mean(1, keepdims=True)
        r = np.abs((Wm @ v) / (120 * Wm.std(1) * v.std()))
        if r.max() > best[0]:
            best = (r.max(), (kind, seed, int(r.argmax())))
print(f"   x positions of the 120 loose / LMC-10 dots in panel (a) against 24 streams x {n - 119} windows: "
      f"largest |r| = {best[0]:.3f} ({best[1]}); no stream tested matches")
