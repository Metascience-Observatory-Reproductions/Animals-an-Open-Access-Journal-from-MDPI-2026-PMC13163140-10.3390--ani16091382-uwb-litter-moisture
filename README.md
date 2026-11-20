# Reproducing data in "Ultra-Wideband Radar-Based Sensing Poultry Litter Moisture Content Monitoring System" with a random number generator

**Summary**

- All 12,510 dots plotted in Figures 5, 7, 9 and 10 (signal energy per frame, predicted versus actual litter moisture content (LMC), frame-level feature values, Bland-Altman differences) lie within 0.001 pt of the output of seeded NumPy generators: `default_rng(2026)` (Figure 5), `default_rng(42)` (Figures 7, 9), `RandomState(43)` (Figure 10). `python replay.py` reproduces all of them.
- Each group of dots is `mean + sd * z` for consecutive standard normals, clipped at fixed bounds. The constants are round in Figures 9, 10 and 7a (for example 50.48 + 4.8 z), not in Figures 5, 7b, 7c.
- The paper calls the dots "one UWB frame" and "frame-level feature distributions" and says the data are "available on request". It never says they were simulated.
- Error statistics recomputed from the plotted dots differ from the paper's Tables 4, 6 and 10.

## Paper

Li H, Qi Z, Ahmed T, Zhang S, He S, Wang Z, Li G. "Ultra-Wideband Radar-Based Sensing Poultry Litter Moisture Content Monitoring System". *Animals* 2026; 16(9): 1382.
DOI: [10.3390/ani16091382](https://doi.org/10.3390/ani16091382) · Europe PMC: [PMC13163140](https://europepmc.org/article/PMC/PMC13163140)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

An ultra-wideband radar measures litter moisture at three antenna heights in four phases. Plotted values:

- Figure 5: "Signal energy (E) versus LMC for each virtual channel (clean cedar shavings, 50 cm antenna height; each point is one UWB frame)." 60 dots per LMC level and channel.
- Figure 7: "Predicted versus actual LMC across Phases 1 and 2." Figure 9: "frame-level feature distributions" with "Individual data points are overlaid as jittered strips". Figure 10: "Bland–Altman agreement plots for Phase 4 data."
- Section 2.6: "10,800 frame-level samples (90 measurements × 120 frames)". Section 2.11: "performed in Python 3.10 using NumPy, SciPy, scikit-learn, and XGBoost." Back matter: "The data presented in this study are available on request."

No sentence says that a plotted value was simulated or illustrative. The only "synthetic" item is the physical "synthetic manure simulant".

## Finding

The dots are vector graphics with exact centres; `extract_figure_points.py` reads them and converts them to axis units with the grid lines. This program generates all of them:

```python
import numpy as np

# Figure 5: 4 channels x 6 LMC levels x 60 frames; (E0, step per 10 % LMC, sd)
rng = np.random.default_rng(2026)
fig5 = {}
for ch, (e0, step, sd) in {"Tx0/Rx0": (67870.1859, 561.7282, 345.6789), "Tx0/Rx1": (2961.2376, 548.8080, 337.7277),
                           "Tx1/Rx0": (2661.8094, 492.9359, 303.3450), "Tx1/Rx1": (92703.3060, 2450.8230, 1508.1981)}.items():
    fig5[ch] = np.concatenate([np.clip(rng.normal(e0 + step * k, sd, 60), e0 - 2.5 * sd, e0 + 10 * sd) for k in range(6)])

# Figure 7: 270 standard normals
z = np.random.default_rng(42).standard_normal(270)
fig7a = {}
for h, cm in enumerate(["30 cm", "50 cm", "70 cm"]):    
    idx = [15 * lv + 5 * h + r for lv in range(6) for r in range(5)]
    fig7a[cm] = np.clip(np.repeat(np.arange(0, 60, 10), 5) + 1.612 * z[idx], 0, 55)
fig7b = {l: np.clip(m + 1.736 * z[90 + 30 * k: 120 + 30 * k], 0, 55) for k, (l, m) in enumerate(zip((10, 30, 50), (13.59431, 33.49888, 53.40344)))}
fig7c = {l: np.clip(m + 1.0 * z[180 + 30 * k: 210 + 30 * k], 0, 55) for k, (l, m) in enumerate(zip((10, 30, 50), (10.0555, 30.00779, 49.96006)))}

# Figure 9: (base, sd) per feature and state; mean = base + sd * LMC / 100
rng = np.random.default_rng(42)
table = {"A_peak": [(50, 4.8), (55, 6.0), (45, 7.2)], "k_peak": [(25, 2.4), (28, 3.0), (22, 3.6)],
         "E": [(35000, 3000), (38000, 3600), (32000, 4200)], "phi_peak": [(120, 9.0), (125, 10.8), (110, 12.0)],
         "delta_phi": [(5.0, 0.48), (4.5, 0.6), (6.0, 0.72)], "tau_bar": [(15, 1.2), (18, 1.5), (12, 1.8)],
         "sigma_tau": [(8, 0.6), (9, 0.72), (10, 0.9)], "SNR": [(25, 1.8), (22, 2.1), (20, 2.4)]}
fig9 = {(f, s): np.concatenate([rng.normal(b + sd * lmc / 100, sd, 120) for lmc in (10, 30, 50)])
        for f, states in table.items() for s, (b, sd) in zip(("loose", "compacted", "caked"), states)}

# Figure 10: 18 chunks of 180 standard normals
z = np.random.RandomState(43).standard_normal(18 * 180)
x_a, y_a, x_b, y_b = [], [], [], []
for chunk in range(18):
    group, level = divmod(chunk, 3)
    z0, z1, z2 = (z[180 * chunk + 60 * j: 180 * chunk + 60 * j + 60] for j in range(3))
    actual = np.clip((10, 30, 50)[level] + 2.0 * z0, 5.0, 45.0)
    pred_a = 0.95 * actual + (6.0 if group % 2 else 2.0) + 1.5 * z1
    pred_b = 0.98 * actual + 0.3 + (0.5 if group % 2 else 0.3) * z2
    x_a += list((pred_a + actual) / 2); y_a += list(pred_a - actual)
    x_b += list((pred_b + actual) / 2); y_b += list(pred_b - actual)
print(len(x_a) + len(x_b), sum(len(v) for v in fig9.values()))
```

- **Draw order.** Dot *i* of a group is draw *i*. Figure 5: channels in panel order, levels 0-50 %, 60 draws each (draws 0-1439). Figure 7: panel a draws 0-89 (15 × level + 5 × height + replicate), b 90-179, c 180-269. Figure 9: feature, state, LMC level, 120 draws each (0-8639). Figure 10: 18 chunks of 180 draws: actual-LMC noise, then panel a noise, then panel b noise.
- **Clipping.** Dots at a bound: 7 in Figure 5 (E0 + 10 sd or E0 - 2.5 sd), 6 in Figure 7a (0), 5 in Figure 7b (55), and in Figure 10 the actual LMC is 5 for 3 dots and 45 for 359 of 1,080 per panel.
- **Constants.** Figure 9: slope per % LMC = sd / 100 in all 24 cells. Figure 10: bias 2 or 6, sd 0.3 or 0.5, alternating by group. Figure 5: sd = 8/13 of the step in all four channels.
- **Tolerance.** A dot position has no printed digits; a dot counts as reproduced within 0.001 pt (the PDF stores coordinates as 32-bit floats, good to about 3e-5 pt). Largest differences: 0.00008 pt (Figure 5), 0.00006 (7), 0.00021 (9), 0.00085 (10).

`python replay.py` (NumPy only) ends with:

```
12510 of 12510 plotted dots (Figures 5, 7, 9, 10) within 0.001 pt of the generated values
```

## Published vs generated values

Some dots; `compare.csv` has all 12,510 (`draw` = stream position of the y value). `published` is read off the axis.

<table>
<tr><th rowspan="2">Figure, panel, series</th><th rowspan="2">dot</th><th rowspan="2">draw</th><th colspan="3">y value</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>Figure 5, Tx0/Rx0, Tx0/Rx0</td><td>1</td><td>0</td><td>67596.0195</td><td>67596.0202</td><td>-7.25e-04</td></tr>
<tr><td>Figure 5, Tx1/Rx1, Tx1/Rx1</td><td>360</td><td>1439</td><td>103927.5876</td><td>103927.5854</td><td>2.19e-03</td></tr>
<tr><td>Figure 7, a, 30 cm</td><td>1</td><td>0</td><td>0.4912</td><td>0.4912</td><td>6.07e-06</td></tr>
<tr><td>Figure 7, b, LMC 10%</td><td>30</td><td>119</td><td>13.1788</td><td>13.1788</td><td>1.37e-06</td></tr>
<tr><td>Figure 9, A_peak, loose</td><td>1</td><td>0</td><td>51.9426</td><td>51.9426</td><td>-1.98e-06</td></tr>
<tr><td>Figure 9, A_peak, loose</td><td>360</td><td>359</td><td>51.6919</td><td>51.6919</td><td>7.67e-06</td></tr>
<tr><td>Figure 9, E, caked</td><td>1</td><td>2880</td><td>33703.4348</td><td>33703.4368</td><td>-2.06e-03</td></tr>
</table>

<table>
<tr><th rowspan="2">Figure 10, panel</th><th rowspan="2">dot</th><th rowspan="2">draw</th><th colspan="3">x: mean moisture (%)</th><th colspan="3">y: difference (%)</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>a</td><td>1</td><td>60</td><td>11.2558</td><td>11.2558</td><td>-4.12e-06</td><td>1.4821</td><td>1.4821</td><td>1.47e-06</td></tr>
<tr><td>b</td><td>1080</td><td>3239</td><td>44.5348</td><td>44.5350</td><td>-2.17e-04</td><td>-0.9300</td><td>-0.9299</td><td>-4.35e-06</td></tr>
</table>

## Figure overlays

Red ring: a published dot the generator reproduces. Black `+`: the generated value. Grey ring: a dot not reproduced (none; `python make_overlays.py`).

![Figure 5: 1440 of 1440 points reproduced](overlays/figure_5_overlay.png)
Figure 5 of Li et al. 2026 (CC BY 4.0), with markers added.

![Figure 7: 270 of 270 points reproduced](overlays/figure_7_overlay.png)
Figure 7 of Li et al. 2026 (CC BY 4.0), with markers added.

![Figure 9: 8640 of 8640 points reproduced](overlays/figure_9_overlay.png)
Figure 9 of Li et al. 2026 (CC BY 4.0), with markers added.

![Figure 9a, loose bedding at 10 % LMC, close-up](overlays/figure_9_zoom_a_loose_10.png)
Close-up of Figure 9 of Li et al. 2026 (CC BY 4.0), with markers added.

![Figure 10: 2160 of 2160 points reproduced](overlays/figure_10_overlay.png)
Figure 10 of Li et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. **Reading the PDF.** 12,510 dots in 39 series; 16 grid-line axes fit their labels to 0.0004 pt.
2. **Controls.** Seeds 0-99 other than the true one put at most 2 of 1,440 (Figure 5), 8 of 270 (7), 3 of 8,640 (9), 1 of 2,160 (10) dots within tolerance.
3. **Error statistics from the dots.** Figure 7a: RMSE 1.19, 1.03, 1.12 % LMC at 30, 50, 70 cm; Table 4: 3.24, 2.48, 3.92. Figure 7b: RMSE 3.60, R² 0.951; Table 6 (Phase 1 model direct): 6.73, 0.82. Figure 7c: 1.03, 0.996; Table 6 (retrained): 3.41, 0.95. Figure 10a: 3.66, 0.935; Table 10 (Phase 3 MoE direct): 10.24, 0.58. Figure 10b: 0.58, 0.998; Table 10 (Phase 4 MoE): 4.53, 0.91. The tables are cross-validated frame-level statistics and the dots may be per-measurement values: a comparison, not proof of a contradiction.
4. **Sample sizes.** Figure 5: 60 dots per level and channel; Methods: 5 replicates × 120 frames. Figure 9: 120 dots per cell; Table 3 and the Phase 3 sample count give 3 replicates × 120 = 360 frames per cell. Figure 7b, c: 30 dots per level for 5 replicates. Figure 10: 1,080 dots per panel for 4,320 samples.
5. **Figure 9 jitter.** The horizontal positions of one 120-dot strip against 24 streams (seeds 0, 1, 42, 43, 123, 2026; PCG64 and legacy; uniform and normal): largest |r| = 0.404, no match.

## Not explained

- **Figure 7b and 7c means** (13.59431, 33.49888, 53.40344 and 10.0555, 30.00779, 49.96006) are linear in LMC to 2e-5 but not round: offsets from the actual LMC are 3.594, 3.499, 3.403 and 0.0555, 0.0078, -0.0399. The sds (1.736, 1.0) are round.
- **Figure 5 constants** (E0, step, sd) are not round; the clip bounds rest on seven clipped dots.
- **Figure 9 jitter** (item 5).
- **Figures 6, 8, 11, 12** (PCA scores, bars) were not reproduced; the corpus screen reported no match on page 15.
- **How the values reached the figures.** A match does not say.

## Technical notes

- `default_rng(seed).normal(m, sd, n)` equals `m + sd * standard_normal(n)`. The detector labelled the streams `numpy_pcg64:normal` (seeds 2026, 42) and `numpy_legacy:normal:even` (seed 43).
- Figure 7 has no printed ticks; its y scale was taken equal to its x scale (square frame, identity line corner to corner). Dots clipped at 0 and 55 confirm it.
- The replay kit below fits `a + b z` per block in pt and demands float32-sized agreement with printed digits, which a position cannot meet: it reports 4 of 7,010 reproduced and the rest within the screen's own fit tolerance. It covered 7,010 of the 12,510 dots (Figure 7a not at all).

## Open checks

- The authors' plotting script or frame-level data would show how the dots were produced; none is available.
- No earlier version (thesis, preprint) was searched for.
- `rngdetect screen` of the Figure 8 dots (all 24 columns, then the 18 panel a columns; `screen/`) stopped at its 600 s limit both times with no hit found before it: not a complete negative result.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam0' | `rng = np.random.default_rng(2026)`, then `158.23797312381535 + -7.132782441703645 * rng.standard_normal(60)` | — | 0–59 | 0 of 58 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam0' | `rng = np.random.default_rng(2026)`, then `146.64720437127716 + -7.1327750134527985 * rng.standard_normal(120)` | — | 60–119 | 0 of 59 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam0' | `rng = np.random.default_rng(2026)`, then `135.05642297092896 + -7.1327780204841496 * rng.standard_normal(180)` | — | 120–179 | 0 of 60 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam0' | `rng = np.random.default_rng(2026)`, then `123.46564138523429 + -7.132786492507947 * rng.standard_normal(240)` | — | 180–239 | 0 of 59 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam0' | `rng = np.random.default_rng(2026)`, then `111.87487621766529 + -7.132783398769041 * rng.standard_normal(300)` | — | 240–299 | 0 of 59 |
| F1B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam0' | `rng = np.random.default_rng(2026)`, then `100.28411826883323 + -7.132775407319874 * rng.standard_normal(360)` | — | 300–359 | 0 of 60 |
| F1B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam1' | `rng = np.random.default_rng(2026)`, then `156.1850852512024 + -6.915228924953445 * rng.standard_normal(420)` | — | 360–419 | 0 of 59 |
| F1B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam1' | `rng = np.random.default_rng(2026)`, then `144.94783252204272 + -6.915228763745914 * rng.standard_normal(480)` | — | 420–479 | 0 of 59 |
| F1B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam1' | `rng = np.random.default_rng(2026)`, then `133.71057779111717 + -6.9152178048965185 * rng.standard_normal(540)` | — | 480–539 | 0 of 58 |
| F1B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam1' | `rng = np.random.default_rng(2026)`, then `122.47334099838942 + -6.915217351296183 * rng.standard_normal(600)` | — | 540–599 | 0 of 59 |
| F1B11 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam1' | `rng = np.random.default_rng(2026)`, then `111.23610534052825 + -6.915218801767407 * rng.standard_normal(660)` | — | 600–659 | 0 of 59 |
| F1B12 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam2' | `rng = np.random.default_rng(2026)`, then `142.96695378818683 + -6.981109492710919 * rng.standard_normal(840)` | — | 780–839 | 0 of 58 |
| F1B13 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam2' | `rng = np.random.default_rng(2026)`, then `131.6226438467586 + -6.981110430970525 * rng.standard_normal(900)` | — | 840–899 | 0 of 59 |
| F1B14 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam2' | `rng = np.random.default_rng(2026)`, then `120.27832786520399 + -6.981114722395702 * rng.standard_normal(960)` | — | 900–959 | 0 of 58 |
| F1B15 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam2' | `rng = np.random.default_rng(2026)`, then `108.93402836195325 + -6.981099206141277 * rng.standard_normal(1020)` | — | 960–1019 | 0 of 59 |
| F1B16 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam2' | `rng = np.random.default_rng(2026)`, then `97.58973358959527 + -6.981106814367628 * rng.standard_normal(1080)` | — | 1020–1079 | 0 of 58 |
| F1B17 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam3' | `rng = np.random.default_rng(2026)`, then `155.37431473275933 + -6.83415142821905 * rng.standard_normal(1140)` | — | 1080–1139 | 0 of 58 |
| F1B18 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam3' | `rng = np.random.default_rng(2026)`, then `144.26880766430605 + -6.834148101990905 * rng.standard_normal(1200)` | — | 1140–1199 | 0 of 59 |
| F1B19 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam3' | `rng = np.random.default_rng(2026)`, then `133.16331474082895 + -6.834148444352421 * rng.standard_normal(1260)` | — | 1200–1259 | 0 of 59 |
| F1B20 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam3' | `rng = np.random.default_rng(2026)`, then `122.05784584680534 + -6.834145379077917 * rng.standard_normal(1320)` | — | 1260–1319 | 0 of 59 |
| F1B21 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam3' | `rng = np.random.default_rng(2026)`, then `110.95235124619143 + -6.834151395579904 * rng.standard_normal(1380)` | — | 1320–1379 | 0 of 59 |
| F1B22 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam2' | `rng = np.random.default_rng(2026)`, then `154.311285657937 + -6.981118203975211 * rng.standard_normal(780)` | — | 720–779 | 0 of 57 |
| F1B23 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam3' | `rng = np.random.default_rng(2026)`, then `99.84684877586292 + -6.834146350490432 * rng.standard_normal(1440)` | — | 1380–1439 | 0 of 56 |
| F1B24 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam1' | `rng = np.random.default_rng(2026)`, then `99.99885452173044 + -6.915226886921314 * rng.standard_normal(720)` | — | 689–719 | 0 of 29 |
| F1B25 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 12], y 'p12-fam1' | `rng = np.random.default_rng(2026)`, then `99.99885527791676 + -6.915221622058168 * rng.standard_normal(679)` | — | 660–678 | 0 of 19 |
| F2B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 14], y 'p14-fam1' | `rng = np.random.default_rng(42)`, then `160.60445534136144 + -3.5095107797091987 * rng.standard_normal(120)` | — | 90–119 | 0 of 29 |
| F2B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 14], y 'p14-fam2' | `rng = np.random.default_rng(42)`, then `120.36520442447492 + -3.509513256538656 * rng.standard_normal(150)` | — | 120–149 | 0 of 29 |
| F2B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 14], y 'p14-fam4' | `rng = np.random.default_rng(42)`, then `167.75854139999217 + -2.0216093783859264 * rng.standard_normal(210)` | — | 180–209 | 0 of 30 |
| F2B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 14], y 'p14-fam5' | `rng = np.random.default_rng(42)`, then `127.42281361568287 + -2.021606152582449 * rng.standard_normal(240)` | — | 210–239 | 0 of 30 |
| F2B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 14], y 'p14-fam6' | `rng = np.random.default_rng(42)`, then `87.08710492993714 + -2.0216077220065842 * rng.standard_normal(270)` | — | 240–269 | 0 of 29 |
| F2B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 14], y 'p14-fam3' | `rng = np.random.default_rng(42)`, then `80.12596222411432 + -3.5095157243914032 * rng.standard_normal(166)` | — | 150–165 | 0 of 11 |
| F3B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam0' | `rng = np.random.default_rng(42)`, then `117.37467312085613 + -5.231162349412171 * rng.standard_normal(120)` | — | 0–119 | 0 of 120 |
| F3B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam0' | `rng = np.random.default_rng(42)`, then `111.79475942879643 + -6.538951965563663 * rng.standard_normal(480)` | — | 360–479 | 0 of 120 |
| F3B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam0' | `rng = np.random.default_rng(42)`, then `122.56228772923517 + -7.846743260983475 * rng.standard_normal(840)` | — | 720–839 | 0 of 120 |
| F3B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam0' | `rng = np.random.default_rng(42)`, then `116.32847389989726 + -5.231160883821289 * rng.standard_normal(240)` | — | 120–239 | 0 of 120 |
| F3B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam0' | `rng = np.random.default_rng(42)`, then `110.48697795421184 + -6.5389522720270525 * rng.standard_normal(600)` | — | 480–599 | 0 of 119 |
| F3B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam0' | `rng = np.random.default_rng(42)`, then `120.99291725529702 + -7.846744569715145 * rng.standard_normal(960)` | — | 840–959 | 0 of 120 |
| F3B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam0' | `rng = np.random.default_rng(42)`, then `115.28221805618452 + -5.231163173017308 * rng.standard_normal(360)` | — | 240–359 | 1 of 119 |
| F3B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam0' | `rng = np.random.default_rng(42)`, then `109.17918681789018 + -6.538950083268711 * rng.standard_normal(720)` | — | 600–719 | 0 of 119 |
| F3B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam0' | `rng = np.random.default_rng(42)`, then `119.42357808440053 + -7.846743134766935 * rng.standard_normal(1080)` | — | 960–1079 | 0 of 119 |
| F3B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam1' | `rng = np.random.default_rng(42)`, then `119.46082172939053 + -5.277490443218414 * rng.standard_normal(1200)` | — | 1080–1199 | 1 of 118 |
| F3B11 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam1' | `rng = np.random.default_rng(42)`, then `112.73204606389857 + -6.596861806379338 * rng.standard_normal(1560)` | — | 1440–1559 | 0 of 119 |
| F3B12 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam1' | `rng = np.random.default_rng(42)`, then `125.79378378812409 + -7.91623681463991 * rng.standard_normal(1920)` | — | 1800–1919 | 0 of 119 |
| F3B13 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam1' | `rng = np.random.default_rng(42)`, then `118.4053593249441 + -5.277489404329121 * rng.standard_normal(1320)` | — | 1200–1319 | 1 of 120 |
| F3B14 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam1' | `rng = np.random.default_rng(42)`, then `111.41266889890382 + -6.596862403385565 * rng.standard_normal(1680)` | — | 1560–1679 | 0 of 120 |
| F3B15 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam1' | `rng = np.random.default_rng(42)`, then `124.21055300631012 + -7.916232513263451 * rng.standard_normal(2040)` | — | 1920–2039 | 0 of 119 |
| F3B16 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam1' | `rng = np.random.default_rng(42)`, then `117.34982776966918 + -5.277489918736144 * rng.standard_normal(1440)` | — | 1320–1439 | 0 of 118 |
| F3B17 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam1' | `rng = np.random.default_rng(42)`, then `110.09330957420234 + -6.596864778435731 * rng.standard_normal(1800)` | — | 1680–1799 | 0 of 118 |
| F3B18 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam1' | `rng = np.random.default_rng(42)`, then `122.62731671132184 + -7.916233794857286 * rng.standard_normal(2160)` | — | 2040–2159 | 0 of 118 |
| F3B19 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam2' | `rng = np.random.default_rng(42)`, then `121.87531182376242 + -5.760906819701583 * rng.standard_normal(2280)` | — | 2160–2279 | 0 of 119 |
| F3B20 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam2' | `rng = np.random.default_rng(42)`, then `115.999216312444 + -6.913089818524163 * rng.standard_normal(2640)` | — | 2520–2639 | 0 of 118 |
| F3B21 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam2' | `rng = np.random.default_rng(42)`, then `127.40582107345968 + -8.065268029967207 * rng.standard_normal(3000)` | — | 2880–2999 | 0 of 118 |
| F3B22 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam2' | `rng = np.random.default_rng(42)`, then `120.72316619853173 + -5.7609086702692665 * rng.standard_normal(2400)` | — | 2280–2399 | 0 of 118 |
| F3B23 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam2' | `rng = np.random.default_rng(42)`, then `114.61657968639105 + -6.913086789345073 * rng.standard_normal(2760)` | — | 2640–2759 | 0 of 119 |
| F3B24 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam2' | `rng = np.random.default_rng(42)`, then `125.7928048951204 + -8.065268938974336 * rng.standard_normal(3120)` | — | 3000–3119 | 0 of 118 |
| F3B25 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam2' | `rng = np.random.default_rng(42)`, then `119.57098500078303 + -5.760905242750646 * rng.standard_normal(2520)` | — | 2400–2519 | 0 of 118 |
| F3B26 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam2' | `rng = np.random.default_rng(42)`, then `113.23397990365241 + -6.91308866778607 * rng.standard_normal(2880)` | — | 2760–2879 | 0 of 119 |
| F3B27 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam2' | `rng = np.random.default_rng(42)`, then `124.17970921371305 + -8.065270402740698 * rng.standard_normal(3240)` | — | 3120–3239 | 0 of 119 |
| F3B28 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam3' | `rng = np.random.default_rng(42)`, then `120.88202917711043 + -6.455845471160186 * rng.standard_normal(3360)` | — | 3240–3359 | 0 of 119 |
| F3B29 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam3' | `rng = np.random.default_rng(42)`, then `117.16635828071949 + -7.747015911791654 * rng.standard_normal(3720)` | — | 3600–3719 | 0 of 119 |
| F3B30 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam3' | `rng = np.random.default_rng(42)`, then `127.84005519884846 + -8.607793900588268 * rng.standard_normal(4080)` | — | 3960–4079 | 0 of 120 |
| F3B31 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam3' | `rng = np.random.default_rng(42)`, then `119.5908834953778 + -6.455846234852559 * rng.standard_normal(3480)` | — | 3360–3479 | 0 of 119 |
| F3B32 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam3' | `rng = np.random.default_rng(42)`, then `115.61698025113219 + -7.74701489605028 * rng.standard_normal(3840)` | — | 3720–3839 | 0 of 120 |
| F3B33 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam3' | `rng = np.random.default_rng(42)`, then `126.11845229352927 + -8.607795983397796 * rng.standard_normal(4200)` | — | 4080–4199 | 0 of 118 |
| F3B34 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam3' | `rng = np.random.default_rng(42)`, then `118.29971615131036 + -6.45584514932684 * rng.standard_normal(3600)` | — | 3480–3599 | 0 of 119 |
| F3B35 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam3' | `rng = np.random.default_rng(42)`, then `114.06757285128354 + -7.747013970210456 * rng.standard_normal(3960)` | — | 3840–3959 | 0 of 119 |
| F3B36 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam3' | `rng = np.random.default_rng(42)`, then `124.39690238702248 + -8.607793902098248 * rng.standard_normal(4320)` | — | 4200–4319 | 0 of 118 |
| F3B37 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam4' | `rng = np.random.default_rng(42)`, then `254.21744673101242 + -4.83542109886921 * rng.standard_normal(4440)` | — | 4320–4439 | 0 of 119 |
| F3B38 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam4' | `rng = np.random.default_rng(42)`, then `259.13346813475965 + -6.044284467231053 * rng.standard_normal(4800)` | — | 4680–4799 | 0 of 119 |
| F3B39 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam4' | `rng = np.random.default_rng(42)`, then `243.9018528208381 + -7.253131377841199 * rng.standard_normal(5160)` | — | 5040–5159 | 0 of 118 |
| F3B40 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 16], y 'p16-fam4' | `rng = np.random.default_rng(42)`, then `253.25031027771385 + -4.835415444609931 * rng.standard_normal(4560)` | — | 4440–4559 | 0 of 118 |
| F4B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(43)`, then `155.62497647755586 + -9.688828612203787 * np.random.standard_normal(1020)` | — | 960–1019 | 0 of 59 |
| F4B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(43)`, then `181.46184304398963 + -9.688824348034407 * np.random.standard_normal(1560)` | — | 1500–1559 | 0 of 59 |
| F4B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(43)`, then `155.6248463890116 + -9.688829273359781 * np.random.standard_normal(2100)` | — | 2040–2099 | 0 of 59 |
| F4B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(43)`, then `181.4617510360763 + -9.688826709271888 * np.random.standard_normal(2640)` | — | 2580–2639 | 0 of 59 |
| F4B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(43)`, then `155.62496358270727 + -9.688828554054544 * np.random.standard_normal(3180)` | — | 3120–3179 | 1 of 58 |
| F4B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 18], y 'p18-fam1' | `np.random.seed(43)`, then `173.18832503208478 + -12.616346123360957 * np.random.standard_normal(1080)` | — | 1020–1079 | 0 of 59 |
| F4B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 18], y 'p18-fam1' | `np.random.seed(43)`, then `173.18841283345674 + -7.5698065906500664 * np.random.standard_normal(1620)` | — | 1560–1619 | 0 of 59 |
| F4B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 18], y 'p18-fam1' | `np.random.seed(43)`, then `173.18837594702563 + -12.616345987025545 * np.random.standard_normal(2160)` | — | 2100–2159 | 0 of 59 |
| F4B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 18], y 'p18-fam1' | `np.random.seed(43)`, then `173.1883178594761 + -7.56981122360587 * np.random.standard_normal(2700)` | — | 2640–2699 | 0 of 58 |
| F4B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 18], y 'p18-fam1' | `np.random.seed(43)`, then `173.18833650492428 + -12.6163448879217 * np.random.standard_normal(3240)` | — | 3180–3239 | 0 of 59 |
| F4B11 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(43)`, then `181.46190404713352 + -9.68882556378216 * np.random.standard_normal(480)` | — | 446–479 | 0 of 32 |
| F4B12 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 18], y 'p18-fam1' | `np.random.seed(43)`, then `173.18829189530814 + -7.569806040542526 * np.random.standard_normal(540)` | — | 506–539 | 0 of 33 |
| F4B13 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(43)`, then `181.46191721512258 + -9.688824337462918 * np.random.standard_normal(445)` | — | 420–444 | 0 of 24 |
| F4B14 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13163140.1/PMC13163140.1.pdf [page 18], y 'p18-fam1' | `np.random.seed(43)`, then `173.18828588374055 + -7.569809679865367 * np.random.standard_normal(505)` | — | 480–504 | 0 of 23 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `Animals-an-Open-Access-Journal-from-MDPI-2026-PMC13163140-10.3390--ani16091382-uwb-litter-moisture.csv` | the dots read from the PDF |
| `axes.csv` | axis calibration |
| `extract_figure_points.py` | reads dots and axes from `sources/10.3390--ani16091382.pdf` |
| `replay.py`, `compare.csv` | regenerates and compares every dot |
| `checks.py` | controls, clips, recomputed statistics |
| `make_overlays.py`, `overlays/` | figure overlays |
| `screen/` | `rngdetect screen` of the Figure 8 dots |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python extract_figure_points.py   # needs sources/10.3390--ani16091382.pdf (open access, CC BY 4.0)
python replay.py
python checks.py
python make_overlays.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "This research received no external funding."
