"""Read the plotted dots of Figures 5, 7, 9 and 10 out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.3390--ani16091382.pdf (open access, CC BY 4.0, not redistributed with this repository).
Writes the two CSV files that every other script of this repository reads:

  axes.csv     the tick marks (grid lines) used to calibrate each panel: PDF coordinate and tick label
  <name>.csv   one row per plotted dot: figure, panel, series, level, dot number (in PDF drawing order),
               PDF x and y coordinates (pt) and the x and y value read off the axes

How it works. Every dot is a filled circle (or triangle, square) in the PDF's vector graphics; its
centre is the centre of its bounding box. Axes are calibrated from the light grey grid lines, each
paired with the numeric tick label printed next to it (value = a + b * pt, least squares; the largest
residual is printed). Where a figure has no grid lines (Figure 7) the plotted x levels (0, 10, ..., 50
% LMC) give the scale, and the y axis has the same scale and limits because the frame is square and its
dashed identity line runs corner to corner. Dots are kept in the order in which the PDF draws them.
The legend markers (one extra marker per group) are recognised and left out.

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--ani16091382.pdf"
OUT = HERE / "Animals-an-Open-Access-Journal-from-MDPI-2026-PMC13163140-10.3390--ani16091382-uwb-litter-moisture.csv"
AXES = HERE / "axes.csv"

BLUE, ORANGE, GREEN, RED, GREY = (0.12, 0.47, 0.71), (1.0, 0.5, 0.05), (0.17, 0.63, 0.17), (0.84, 0.15, 0.16), (0.5, 0.5, 0.5)
FEATURES = ["A_peak", "k_peak", "E", "phi_peak", "delta_phi", "tau_bar", "sigma_tau", "SNR"]
STATES = {BLUE: "loose", ORANGE: "compacted", RED: "caked"}
TX = ["Tx0/Rx0", "Tx0/Rx1", "Tx1/Rx0", "Tx1/Rx1"]
H30 = {BLUE: "30 cm", GREEN: "50 cm", ORANGE: "70 cm"}
LMC_OF = {BLUE: 10, ORANGE: 30, GREEN: 50}   # Figure 7b, c: marker colour = LMC level
GREY_LINE = 0.8
TOL_PT = 0.001   # tolerance of a dot position, in pt (the PDF stores coordinates as 32-bit floats: about 3e-5 pt at these sizes)


def parse_label(s):
    s = s.replace("−", "-").strip()
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)×10(-?\d+)", s)
    if m:
        return float(m.group(1)) * 10 ** int(m.group(2))
    return float(s) if re.fullmatch(r"-?\d+(?:\.\d+)?", s) else None


def frames(page):
    """Panel frames: pairs of dark vertical spines with the same y range -> (x0, x1, y0, y1)."""
    vs = []
    for d in page.get_drawings():
        r = d["rect"]
        if len(d["items"]) == 1 and d["type"] == "s" and d["color"] and d["color"][0] < 0.3 \
                and r.width < 0.01 and r.height > 50:
            vs.append((r.x0, r.y0, r.y1))
    vs.sort()
    out, used = [], set()
    for i, (x, a, b) in enumerate(vs):
        for j in range(i + 1, len(vs)):
            if i not in used and j not in used and abs(a - vs[j][1]) < 0.5 and abs(b - vs[j][2]) < 0.5 \
                    and vs[j][0] > x + 30:
                out.append((x, vs[j][0], a, b))
                used |= {i, j}
    return sorted(out, key=lambda f: (round(f[2] / 50), f[0]))


def gridlines(page, fr):
    x0, x1, y0, y1 = fr
    hs, vs = set(), set()
    for d in page.get_drawings():
        r = d["rect"]
        if d["type"] == "s" and len(d["items"]) == 1 and d["color"] and abs(d["color"][0] - GREY_LINE) < 0.02:
            if r.height < 0.01 and abs(r.x0 - x0) < 2 and abs(r.x1 - x1) < 2 and y0 - 1 <= r.y0 <= y1 + 1:
                hs.add(round(r.y0, 4))
            if r.width < 0.01 and abs(r.y0 - y0) < 2 and abs(r.y1 - y1) < 2 and x0 - 1 <= r.x0 <= x1 + 1:
                vs.add(round(r.x0, 4))
    return sorted(hs), sorted(vs)


def label_words(page, fr, axis):
    x0, x1, y0, y1 = fr
    out = []
    for w in page.get_text("words"):
        if not re.fullmatch(r"[−\-\d.×]+\d*", w[4]) or parse_label(w[4]) is None:
            continue
        if axis == "y" and x0 - 40 < w[2] <= x0 + 0.5 and y0 - 6 < w[1] < y1 + 6:
            out.append(((w[1] + w[3]) / 2, parse_label(w[4])))
        if axis == "x" and y1 - 0.5 <= w[1] < y1 + 14 and x0 - 8 < w[0] < x1 + 8:
            out.append(((w[0] + w[2]) / 2, parse_label(w[4])))
    return out


def fix_signs(pairs, y_axis):
    """The minus signs are drawn as separate glyphs and missing from the text: restore them from the
    monotone order of the ticks (values rise upwards on a y axis, to the right on an x axis)."""
    pairs = sorted(pairs, reverse=y_axis)           # lowest value first
    vals = [abs(v) for _, v in pairs]
    if 0 not in vals:
        return pairs
    z = vals.index(0)
    return [(p, -v if i < z else v) for i, ((p, _), v) in enumerate(zip(pairs, vals))]


# Figure 5, Tx1/Rx1: the four equally spaced grid lines are labelled 9.0, 9.5, 1.0 and 1.1 (x 10^5 or 10^4);
# the equal spacing makes the top label the rounded 1.05 x 10^5 (one decimal printed).
LABEL_OVERRIDE = {("Figure 5", "Tx1/Rx1", 110000): 105000.0}


def calibrate(grid, labels, y_axis, name, axes_rows, fig, panel, axis):
    """Pair each grid line with the nearest tick label; fit value = a + b * pt."""
    labels = [(p, LABEL_OVERRIDE.get((fig, panel, round(v)), v)) for p, v in labels]
    labels = fix_signs(labels, y_axis)
    pts, vals = [], []
    for g in grid:
        lab = min(labels, key=lambda t: abs(t[0] - g))
        if abs(lab[0] - g) < 1.0:
            pts.append(g)
            vals.append(lab[1])
            axes_rows.append({"figure": fig, "panel": panel, "axis": axis, "tick_pt": f"{g:.3f}",
                              "tick_label": f"{lab[1]:g}"})
    b, a = np.polyfit(pts, vals, 1)
    res = np.abs(a + b * np.array(pts) - np.array(vals)).max()
    print(f"{fig} {panel} {axis}: {len(pts)} ticks, value = {a:.5f} + {b:.6f} * pt, largest tick residual {res:.5f}")
    return a, b


def marks(page):
    """Filled markers (circle = 8 curves, triangle = 3 segments, square = 1 rectangle), in drawing order."""
    out = []
    for d in page.get_drawings():
        r = d["rect"]
        if d["type"] in ("f", "fs") and d["fill"] and 0.5 < r.width < 8 and abs(r.width - r.height) < 0.3 \
                and len(d["items"]) in (1, 3, 8):
            out.append({"seq": d["seqno"], "x": (r.x0 + r.x1) / 2, "y": (r.y0 + r.y1) / 2, "w": round(r.width, 1),
                        "fill": tuple(round(float(v), 2) for v in d["fill"]), "n": len(d["items"])})
    return sorted(out, key=lambda m: m["seq"])


def level_centres(dots, n):
    """Exact x of each plotted level: mean over the dots of a level (the dots of a level share one x)."""
    by = defaultdict(list)
    for m in dots:
        by[round(m["x"], 1)].append(m["x"])
    assert len(by) == n, (sorted(by), n)
    return [float(np.mean(v)) for _, v in sorted(by.items())]


def in_frame(m, fr, pad=3.0, y_free=False):
    x0, x1, y0, y1 = fr
    return x0 - pad <= m["x"] <= x1 + pad and (y_free or y0 - pad <= m["y"] <= y1 + pad)


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    doc = fitz.open(str(PDF))
    rows, axes_rows = [], []

    def add(fig, panel, series, level, dots, fx, fy):
        for i, m in enumerate(dots, 1):
            rows.append({"figure": fig, "panel": panel, "series": series, "level": level, "dot": i,
                         "draw_order": m["seq"], "x_pt": f"{m['x']:.4f}", "y_pt": f"{m['y']:.4f}",
                         "x_value": "" if fx is None else f"{fx[0] + fx[1] * m['x']:.5f}",
                         "y_value": f"{fy[0] + fy[1] * m['y']:.5f}",
                         "x_tol": "" if fx is None else f"{TOL_PT * abs(fx[1]):.6f}",
                         "y_tol": f"{TOL_PT * abs(fy[1]):.6f}"})

    # ---- Figure 5 (page 12): four panels, one colour each, signal energy versus LMC
    page = doc[11]
    fr5 = [f for f in frames(page) if f[3] < 200]
    mk = [m for m in marks(page) if m["w"] == 2.3 and m["fill"] != (0.15, 0.15, 0.15)]
    for k, fr in enumerate(fr5):
        hs, _ = gridlines(page, fr)
        fy = calibrate(hs, label_words(page, fr, "y"), True, "", axes_rows, "Figure 5", TX[k], "y")
        dots = [m for m in mk if in_frame(m, fr)]
        # x: the six LMC levels 0, 10, ..., 50 sit at equal spacing; fit pt -> %
        bx, ax_ = np.polyfit(level_centres(dots, 6), [0, 10, 20, 30, 40, 50], 1)
        add("Figure 5", TX[k], TX[k], "", dots, (ax_, bx), fy)
        for r in rows[-len(dots):]:
            r["level"] = int(round(ax_ + bx * float(r["x_pt"]) , -1))

    # ---- Figure 7 (page 14): predicted versus actual LMC, no grid lines
    page = doc[13]
    fr7 = frames(page)
    mk = marks(page)
    for k, fr in enumerate(fr7):
        pan = "abc"[k]
        ms = [m for m in mk if in_frame(m, fr, y_free=True)]
        groups = defaultdict(list)
        for m in ms:
            groups[(m["fill"], m["n"], m["w"])].append(m)
        # x scale from the plotted levels (panel a has all six)
        levels = [0, 10, 20, 30, 40, 50] if k == 0 else [10, 30, 50]
        alll = level_centres([m for g in groups.values() for m in sorted(g, key=lambda t: t["seq"])[:-1]], len(levels))
        bx, ax_ = np.polyfit(alll, levels, 1)
        # y axis: same scale and limits as x (square frame, identity line corner to corner):
        # the value at the frame's left edge is the lower limit of both axes
        lo = ax_ + bx * fr[0]
        fy = (lo + bx * fr[3], -bx)
        y_zero = (fy[0]) / bx
        print(f"Figure 7 {pan}: {1 / bx:.5f} pt per % LMC; axis lower limit {lo:.4f}; y(0) at {y_zero:.4f} pt")
        axes_rows.append({"figure": "Figure 7", "panel": pan, "axis": "y", "tick_pt": f"{y_zero:.3f}", "tick_label": "0"})
        for g in groups.values():
            g.sort(key=lambda m: m["seq"])
        for (fill, n, w), g in groups.items():
            g = g[:-1]                                          # last marker = legend key
            series = H30[fill] if k == 0 else f"LMC {LMC_OF[fill]}%"
            add("Figure 7", pan, series, "", g, (ax_, bx), fy)
            for r in rows[-len(g):]:
                r["level"] = round(float(r["x_value"]))
    # ---- Figure 9 (page 16): violin strips, eight panels
    page = doc[15]
    fr9 = frames(page)
    mk = [m for m in marks(page) if m["w"] == 0.7]
    words = page.get_text("words")
    for k, fr in enumerate(fr9):
        hs, _ = gridlines(page, fr)
        scale = 1.0
        for w in words:
            if re.fullmatch(r"×10\d", w[4]) and fr[0] - 45 < w[0] < fr[0] + 30 and fr[2] - 18 < w[1] < fr[2] + 3:
                scale = 10 ** int(w[4][3:])
        labs = [(p, v * scale) for p, v in label_words(page, fr, "y")]
        fy = calibrate(hs, labs, True, "", axes_rows, "Figure 9", FEATURES[k], "y")
        dots = [m for m in mk if in_frame(m, fr, pad=8)]
        by_col = defaultdict(list)
        for m in dots:
            by_col[m["fill"]].append(m)
        for fill, g in by_col.items():
            g.sort(key=lambda m: m["seq"])
            assert len(g) == 360, (k, fill, len(g))
            add("Figure 9", FEATURES[k], STATES[fill], "", g, None, fy)
            for i, r in enumerate(rows[-360:]):
                r["level"] = [10, 30, 50][i // 120]

    # ---- Figure 10 (page 18): Bland-Altman plots
    page = doc[17]
    fr10 = frames(page)
    mk = marks(page)
    for fr in fr10[:2]:
        w = 2.9 if fr[0] < 300 else 3.0
        pan = "a" if w == 2.9 else "b"
        hs, vs = gridlines(page, fr)
        fy = calibrate(hs, label_words(page, fr, "y"), True, "", axes_rows, "Figure 10", pan, "y")
        fx = calibrate(vs, label_words(page, fr, "x"), False, "", axes_rows, "Figure 10", pan, "x")
        dots = [m for m in mk if m["w"] == w and m["fill"] == GREY and in_frame(m, fr)]
        add("Figure 10", pan, "agreement", "", dots, fx, fy)

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(axes_rows[0]))
        wr.writeheader()
        wr.writerows(axes_rows)
    n = defaultdict(int)
    for r in rows:
        n[(r["figure"], r["panel"], r["series"])] += 1
    print(f"wrote {OUT.name}: {len(rows)} dots in {len(n)} series; wrote {AXES.name}")
    for fig in ("Figure 5", "Figure 7", "Figure 9", "Figure 10"):
        print(f"  {fig}: {sum(v for k, v in n.items() if k[0] == fig)} dots")


if __name__ == "__main__":
    main()
