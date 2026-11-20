"""Regenerate the plotted dots of Figures 5, 7, 9 and 10 with NumPy and compare them with the
positions read off the article PDF (extract_figure_points.py -> the points CSV).

NumPy only. Writes compare.csv (published, generated, diff for every dot) and exits non-zero unless
every dot is within its tolerance of the generated value. A dot position in a PDF has no printed
digits, so the tolerance is 0.001 pt of the dot's position, converted to axis units (columns y_tol and
x_tol of the points CSV); the PDF stores positions as 32-bit floats, good to about 3e-5 pt.

Four generators are involved (all four recipes are written out below, one per figure):
  Figure 5   np.random.default_rng(2026)       4 channels x 6 LMC levels x 60 normal draws, clipped
  Figure 7   np.random.default_rng(42)         panel a: 90 draws, panel b: 90, panel c: 90
  Figure 9   np.random.default_rng(42)         8 features x 3 states x 3 LMC levels x 120 draws
  Figure 10  np.random.RandomState(seed)         18 chunks of 180 standard normals (3 x 60)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = HERE / "Animals-an-Open-Access-Journal-from-MDPI-2026-PMC13163140-10.3390--ani16091382-uwb-litter-moisture.csv"

# ---------------------------------------------------------------- Figure 5 (seed 2026)
# channel -> (E at 0% LMC, step per 10% LMC, sd); frames of one level are 60 consecutive normals
FIG5 = {
    "Tx0/Rx0": (67870.1859, 561.7282, 345.6789),
    "Tx0/Rx1": (2961.2376, 548.8080, 337.7277),
    "Tx1/Rx0": (2661.8094, 492.9359, 303.3450),
    "Tx1/Rx1": (92703.3060, 2450.8230, 1508.1981),
}


def figure5(seed=2026):
    rng = np.random.default_rng(seed)
    out = {}
    for ch, (a0, step, sd) in FIG5.items():
        vals, pos = [], []
        for level in range(6):
            pos.extend(range(len(vals), len(vals) + 60))
            vals.extend(np.clip(rng.normal(a0 + step * level, sd, 60), a0 - 2.5 * sd, a0 + 10 * sd))
        out[("Figure 5", ch, ch)] = dict(y=np.array(vals), pos=np.array(pos) + 360 * list(FIG5).index(ch))
    return out


# ---------------------------------------------------------------- Figure 7 (seed 42)
FIG7B = (13.59431, 33.49888, 53.40344)    # mean of the predicted LMC at 10, 30, 50 % (panel b), sd 1.736
FIG7C = (10.05550, 30.00779, 49.96006)    # same for panel c, sd 1.0


def figure7(seed=42):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(270)
    out = {}
    # panel a: level-major, then antenna height, then 5 replicates: predicted = actual + 1.612 z, clipped to 0..55
    for h, name in enumerate(["30 cm", "50 cm", "70 cm"]):
        idx = np.array([lv * 15 + h * 5 + r for lv in range(6) for r in range(5)])
        actual = np.repeat(np.arange(0, 60, 10), 5)
        out[("Figure 7", "a", name)] = dict(y=np.clip(actual + 1.612 * z[idx], 0, 55), pos=idx)
    for panel, means, sd, start in (("b", FIG7B, 1.736, 90), ("c", FIG7C, 1.0, 180)):
        for k, lmc in enumerate((10, 30, 50)):
            idx = np.arange(start + 30 * k, start + 30 * k + 30)
            out[("Figure 7", panel, f"LMC {lmc}%")] = dict(y=np.clip(means[k] + sd * z[idx], 0, 55), pos=idx)
    return out


# ---------------------------------------------------------------- Figure 9 (seed 42)
# feature -> state -> (mean at 0 % LMC, sd); mean at LMC = base + sd * LMC / 100
FIG9 = {
    "A_peak":    {"loose": (50, 4.8), "compacted": (55, 6.0), "caked": (45, 7.2)},
    "k_peak":    {"loose": (25, 2.4), "compacted": (28, 3.0), "caked": (22, 3.6)},
    "E":         {"loose": (35000, 3000), "compacted": (38000, 3600), "caked": (32000, 4200)},
    "phi_peak":  {"loose": (120, 9.0), "compacted": (125, 10.8), "caked": (110, 12.0)},
    "delta_phi": {"loose": (5.0, 0.48), "compacted": (4.5, 0.6), "caked": (6.0, 0.72)},
    "tau_bar":   {"loose": (15, 1.2), "compacted": (18, 1.5), "caked": (12, 1.8)},
    "sigma_tau": {"loose": (8, 0.6), "compacted": (9, 0.72), "caked": (10, 0.9)},
    "SNR":       {"loose": (25, 1.8), "compacted": (22, 2.1), "caked": (20, 2.4)},
}


def figure9(seed=42):
    rng = np.random.default_rng(seed)
    out = {}
    pos = 0
    for feat, states in FIG9.items():
        for state, (base, sd) in states.items():
            vals = []
            for lmc in (10, 30, 50):
                vals.extend(rng.normal(base + sd * lmc / 100, sd, 120))
            out[("Figure 9", feat, state)] = dict(y=np.array(vals), pos=pos + np.arange(360))
            pos += 360
    return out


# ---------------------------------------------------------------- Figure 10 (seed 43, legacy generator)
def figure10(seed=43):
    z = np.random.RandomState(seed).standard_normal(18 * 180)
    xa, ya, xb, yb, pa, pb = [], [], [], [], [], []
    for chunk in range(18):
        group, level = divmod(chunk, 3)
        z0, z1, z2 = (z[180 * chunk + 60 * j: 180 * chunk + 60 * j + 60] for j in range(3))
        actual = np.clip((10, 30, 50)[level] + 2.0 * z0, 5.0, 45.0)
        odd = group % 2                                      # 0, 2, 4: first condition; 1, 3, 5: second
        pred_a = 0.95 * actual + (6.0 if odd else 2.0) + 1.5 * z1
        pred_b = 0.98 * actual + 0.3 + (0.5 if odd else 0.3) * z2
        xa.extend((pred_a + actual) / 2); ya.extend(pred_a - actual)
        xb.extend((pred_b + actual) / 2); yb.extend(pred_b - actual)
        pa.extend(180 * chunk + 60 + np.arange(60)); pb.extend(180 * chunk + 120 + np.arange(60))
    return {("Figure 10", "a", "agreement"): dict(x=np.array(xa), y=np.array(ya), pos=np.array(pa)),
            ("Figure 10", "b", "agreement"): dict(x=np.array(xb), y=np.array(yb), pos=np.array(pb))}


def sci(d):
    return "0" if d == 0 else f"{d:.2e}"


def main():
    gen = {}
    for f in (figure5, figure7, figure9, figure10):
        gen.update(f())
    rows = list(csv.DictReader(open(POINTS, newline="", encoding="utf-8")))
    out, bad, per = [], 0, {}
    for r in rows:
        key = (r["figure"], r["panel"], r["series"])
        g = gen[key]
        i = int(r["dot"]) - 1
        yp, yg = float(r["y_value"]), float(g["y"][i])
        ok = abs(yp - yg) <= float(r["y_tol"])
        rec = {"figure": r["figure"], "panel": r["panel"], "series": r["series"], "level": r["level"], "dot": r["dot"],
               "stream_position": int(g["pos"][i]),
               "y_published": repr(yp), "y_generated": repr(yg), "y_diff": sci(yp - yg), "y_tolerance": r["y_tol"],
               "x_published": "", "x_generated": "", "x_diff": "", "x_tolerance": ""}
        if "x" in g:
            xp, xg = float(r["x_value"]), float(g["x"][i])
            ok = ok and abs(xp - xg) <= float(r["x_tol"])
            rec.update(x_published=repr(xp), x_generated=repr(xg), x_diff=sci(xp - xg), x_tolerance=r["x_tol"])
        out.append(rec)
        bad += not ok
        t = per.setdefault(r["figure"], [0, 0])
        t[1] += 1
        t[0] += ok
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for fig, (n_ok, n) in per.items():
        print(f"{fig}: {n_ok} of {n} dots within tolerance")
    n_all = len(rows)
    print(f"{n_all - bad} of {n_all} plotted dots (Figures 5, 7, 9, 10) within 0.001 pt of the generated values")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
