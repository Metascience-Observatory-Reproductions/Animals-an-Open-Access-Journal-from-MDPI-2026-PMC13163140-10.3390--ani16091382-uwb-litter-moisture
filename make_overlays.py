"""Draw overlays: the plotted dots of Figures 5, 7, 9 and 10 that replay.py reproduces, on the figure itself.

Reads sources/10.3390--ani16091382.pdf, the points CSV (extract_figure_points.py) and compare.csv
(replay.py); writes overlays/figure_<N>_overlay.png (two panels of the same crop of the PDF page: the
figure as published, and the figure with markers) and overlays/figure_9_zoom_a_loose_10.png.

  red ring   a published dot that replay.py reproduces (within its tolerance)
  black +    the generated value, at the dot's own position on the other axis (Figure 10: both axes are
             generated) and at the generated value's position on the matched axis, converted to PDF
             coordinates with the same axis calibration as the extraction
  grey ring  an extracted dot that is not reproduced

Run:  python make_overlays.py     (after extract_figure_points.py and replay.py)
"""

import csv
from collections import defaultdict
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--ani16091382.pdf"
POINTS = HERE / "Animals-an-Open-Access-Journal-from-MDPI-2026-PMC13163140-10.3390--ani16091382-uwb-litter-moisture.csv"
OUT = HERE / "overlays"

# figure -> (PDF page, crop rectangle in pt, pixels per pt, ring radius in pt)
FIGS = {
    "Figure 5": (12, (40, 70, 570, 215), 6.0, 2.1),
    "Figure 7": (14, (150, 70, 570, 235), 6.0, 2.3),
    "Figure 9": (16, (30, 70, 570, 325), 4.0, 1.1),
    "Figure 10": (18, (150, 108, 570, 262), 6.0, 2.6),
}
TITLES = {
    "Figure 5": "numpy default_rng(2026) normal draws 0-1439",
    "Figure 7": "numpy default_rng(42) normal draws 0-269",
    "Figure 9": "numpy default_rng(42) normal draws 0-8639",
    "Figure 10": "numpy RandomState(43) standard normals 0-3239",
}
# label of each group: (figure, panel) -> text; placed at the panel's top left
LABELS = {
    ("Figure 5", "Tx0/Rx0"): "draws 0-359:\nE = E0 + step*level + sd*z", ("Figure 5", "Tx0/Rx1"): "draws 360-719",
    ("Figure 5", "Tx1/Rx0"): "draws 720-1079", ("Figure 5", "Tx1/Rx1"): "draws 1080-1439",
}
SUBTITLES = {
    "Figure 7": "a: draws 0-89, LMC + 1.612 z   b: draws 90-179, mean + 1.736 z   c: draws 180-269, mean + 1.0 z",
    "Figure 10": "18 chunks of 180 draws: actual = clip(LMC + 2 z0, 5, 45); a: 0.95 actual + bias + 1.5 z1; b: 0.98 actual + 0.3 + sd z2",
}
FEATURE_DRAWS = {"A_peak": "0-1079", "k_peak": "1080-2159", "E": "2160-3239", "phi_peak": "3240-4319",
                 "delta_phi": "4320-5399", "tau_bar": "5400-6479", "sigma_tau": "6480-7559", "SNR": "7560-8639"}


def load():
    pts = list(csv.DictReader(open(POINTS, newline="", encoding="utf-8")))
    cmp_ = list(csv.DictReader(open(HERE / "compare.csv", newline="", encoding="utf-8")))
    assert len(pts) == len(cmp_)
    recs = []
    for p, c in zip(pts, cmp_):
        assert (p["figure"], p["panel"], p["series"], p["dot"]) == (c["figure"], c["panel"], c["series"], c["dot"])
        ok = abs(float(c["y_diff"])) <= float(c["y_tolerance"])
        if c["x_diff"]:
            ok = ok and abs(float(c["x_diff"])) <= float(c["x_tolerance"])
        recs.append(dict(p, ok=ok, yg=float(c["y_generated"]), xg=float(c["x_generated"]) if c["x_generated"] else None,
                         pos=int(c["stream_position"]),
                         diff=max(abs(float(c["y_diff"])) / float(c["y_tolerance"]),
                                  abs(float(c["x_diff"])) / float(c["x_tolerance"]) if c["x_diff"] else 0.0) * 0.001))
    return recs


def inverse_maps(recs):
    """pt = a + b * value for the y axis (and the x axis where x_value exists) of each panel."""
    ym, xm = {}, {}
    grp = defaultdict(list)
    for r in recs:
        grp[(r["figure"], r["panel"])].append(r)
    for k, rs in grp.items():
        yv = np.array([float(r["y_value"]) for r in rs])
        yp = np.array([float(r["y_pt"]) for r in rs])
        ym[k] = np.polyfit(yv, yp, 1)
        if rs[0]["x_value"] != "":
            xv = np.array([float(r["x_value"]) for r in rs])
            xp = np.array([float(r["x_pt"]) for r in rs])
            if xv.std() > 0:
                xm[k] = np.polyfit(xv, xp, 1)
    return ym, xm


def render_crop(page, clip, scale):
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=fitz.Rect(*clip), alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)


def draw(ax, img, clip):
    ax.imshow(img, extent=(clip[0], clip[2], clip[3], clip[1]), interpolation="lanczos")
    ax.set_xlim(clip[0], clip[2])
    ax.set_ylim(clip[3], clip[1])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def fs(scale, base):
    """font size in points that stays legible on a figure drawn at `scale` pixels per pt"""
    return base * min(scale, 8) * 0.72 * 1.7


def overlay(fig_name, recs, ym, xm, doc, clip=None, scale=None, tag="overlay", ring=None, with_labels=True, marker_scale=1.0):
    page_no, crop, sc, rad = FIGS[fig_name]
    clip = clip or crop
    scale = scale or sc
    ring = ring or rad
    img = render_crop(doc[page_no - 1], clip, scale)
    rs = [r for r in recs if r["figure"] == fig_name]
    n_ok = sum(r["ok"] for r in rs)
    w = (clip[2] - clip[0]) * scale / 100
    h = (clip[3] - clip[1]) * scale / 100
    fig, axs = plt.subplots(1, 2, figsize=(2 * w + 0.2, h + 0.5), dpi=100)
    draw(axs[0], img, clip)
    draw(axs[1], img, clip)
    axs[0].set_title(f"{fig_name} as published", fontsize=fs(scale, 2.6))
    axs[1].set_title(f"{fig_name}: {n_ok} of {len(rs)} dots reproduced by {TITLES[fig_name]}"
                     + ("\n" + SUBTITLES[fig_name] if fig_name in SUBTITLES else ""), fontsize=fs(scale, 2.2))
    inside = lambda x, y: clip[0] <= x <= clip[2] and clip[1] <= y <= clip[3]
    lw = 0.35 * min(marker_scale, 3) if len(rs) > 5000 else 0.7
    for r in rs:
        x, y = float(r["x_pt"]), float(r["y_pt"])
        if not inside(x, y):
            continue
        axs[1].add_patch(plt.Circle((x, y), ring, fill=False, lw=lw, ec="red" if r["ok"] else "0.45", zorder=3 if r["ok"] else 2))
        if r["ok"]:
            k = (fig_name, r["panel"])
            gy = ym[k][1] + ym[k][0] * r["yg"]
            gx = xm[k][1] + xm[k][0] * r["xg"] if r["xg"] is not None else x
            axs[1].plot([gx], [gy], marker="+", ms=(2.2 if len(rs) > 5000 else 4.0) * marker_scale, mew=0.45 if len(rs) > 5000 else 0.8,
                        color="black", zorder=4)
    if with_labels:
        panels = {}
        for r in rs:
            panels.setdefault(r["panel"], []).append(r)
        for pan, prs in panels.items():
            text = LABELS.get((fig_name, pan)) or (f"draws {FEATURE_DRAWS[pan]}" if fig_name == "Figure 9" else None)
            if not text:
                continue
            x0 = min(float(r["x_pt"]) for r in prs)
            y0 = min(float(r["y_pt"]) for r in prs)
            if fig_name == "Figure 9":
                # above the top of the panel's dots
                ys = [float(r["y_pt"]) for r in prs]
                y0 = min(ys) - 3
            axs[1].text(x0, y0 - 3 if fig_name != "Figure 9" else y0, text, fontsize=fs(scale, 1.8), color="darkred", va="bottom",
                        bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8), zorder=5)
    big = max(r["diff"] for r in rs if r["ok"]) if n_ok else 0.0
    handles = [plt.Line2D([], [], marker="o", ls="", mfc="none", mec="red", label="published dot reproduced"),
               plt.Line2D([], [], marker="+", ls="", color="black", label="generated value"),
               plt.Line2D([], [], marker="o", ls="", mfc="none", mec="0.45", label="dot not reproduced")]
    axs[1].legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=fs(scale, 2.0), frameon=False)
    fig.text(0.99, 0.005, f"largest |published - generated| = {big:.5f} pt of the dot position", ha="right", fontsize=fs(scale, 1.8))
    OUT.mkdir(exist_ok=True)
    path = OUT / (f"figure_{fig_name.split()[1]}_{tag}.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"{path.relative_to(HERE)}: {n_ok} of {len(rs)} dots reproduced; largest difference {big:.5f} pt")


def main():
    recs = load()
    ym, xm = inverse_maps(recs)
    doc = fitz.open(str(PDF))
    for name in FIGS:
        overlay(name, recs, ym, xm, doc)
    # close-up of one dense strip: Figure 9a, loose bedding at 10 % LMC (draws 0-119)
    rs = [r for r in recs if r["figure"] == "Figure 9" and r["panel"] == "A_peak" and r["series"] == "loose" and r["level"] == "10"]
    xs = [float(r["x_pt"]) for r in rs]
    ys = [float(r["y_pt"]) for r in rs]
    clip = (min(xs) - 22, min(ys) - 30, max(xs) + 22, max(ys) + 30)
    sub = [r for r in recs if r["figure"] != "Figure 9" or r in rs]
    overlay_zoom(recs, ym, xm, doc, clip, rs)


def overlay_zoom(recs, ym, xm, doc, clip, rs):
    """Close-up (about 24 px per pt) of one strip of Figure 9; the figure as published on the left."""
    scale = 14.0
    img = render_crop(doc[15], clip, scale)
    w = (clip[2] - clip[0]) * scale / 100
    h = (clip[3] - clip[1]) * scale / 100
    fig, axs = plt.subplots(1, 2, figsize=(2 * w + 0.2, h + 0.5), dpi=100)
    draw(axs[0], img, clip)
    draw(axs[1], img, clip)
    axs[0].set_title("Figure 9a, loose, 10% LMC, as published", fontsize=9)
    n_ok = sum(r["ok"] for r in rs)
    axs[1].set_title(f"{n_ok} of {len(rs)} dots reproduced (draws 0-119)", fontsize=9)
    for r in rs:
        x, y = float(r["x_pt"]), float(r["y_pt"])
        axs[1].add_patch(plt.Circle((x, y), 1.0, fill=False, lw=1.0, ec="red" if r["ok"] else "0.45"))
        if r["ok"]:
            gy = ym[("Figure 9", "A_peak")][1] + ym[("Figure 9", "A_peak")][0] * r["yg"]
            axs[1].plot([x], [gy], marker="+", ms=7, mew=1.0, color="black", zorder=4)
    handles = [plt.Line2D([], [], marker="o", ls="", mfc="none", mec="red", label="published dot reproduced"),
               plt.Line2D([], [], marker="+", ls="", color="black", label="generated value"),
               plt.Line2D([], [], marker="o", ls="", mfc="none", mec="0.45", label="dot not reproduced")]
    axs[1].legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8, frameon=False)
    big = max(r["diff"] for r in rs if r["ok"])
    fig.text(0.99, 0.005, f"largest |published - generated| = {big:.5f} pt of the dot position", ha="right", fontsize=8)
    path = OUT / "figure_9_zoom_a_loose_10.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"{path.relative_to(HERE)}: {n_ok} of {len(rs)} dots")


if __name__ == "__main__":
    main()
