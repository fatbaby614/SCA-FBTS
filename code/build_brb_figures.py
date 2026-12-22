"""Build the vector figures (PDF, 190 mm wide) for the Brain Research Bulletin manuscript.

Every plotted value is read from the result files named in each function.
Figure 1 is a methods schematic. Its icons do not encode observed data.
Run:  python code/build_brb_figures.py
Only manuscript Figures 1 and 4:  python code/build_brb_figures.py workflow hypnogram
"""
import json
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patches
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from build_jsr_tables import AUDIT, FAIR, STAGES, matrix, stage_f1  # noqa: E402

RESULTS = ROOT / "results"
FIG = ROOT / "paper" / "BrainResearchBulletin" / "figures"
WIDTH = 7.48  # 190 mm
PREVIEW = Path(tempfile.gettempdir()) / "brb_fig_preview"

# Algorithm palette shared by every figure (colour-blind safe).
TEAL, GOLD, BLUE, LBLUE, SLATE = "#00756e", "#ae580a", "#416d9c", "#7a9cc6", "#627480"
GREY1, GREY2, INK = "#a3adb5", "#cfd4d8", "#202f3d"
DISPLAY = {  # run identifier -> manuscript display name
    "SCA-FBTS": "SCA-FBTS",
    "SCA-FBTS-full": "SCA-FBTS",
    "HandcraftedFeatures+RF": "Handcrafted features + RF",
    "HandcraftedFeatures": "Handcrafted features + RF",
    "Handcrafted+RF": "Handcrafted features + RF",
    "RF": "Handcrafted features + RF",
    "TinySleepNet": "TinySleepNet-inspired CNN",
    "DeepSleepNet": "DeepSleepNet-inspired CNN",
    "SSC-SleepNet": "CNN–Transformer",
    "RiemannTangentSpace": "Riemannian TS",
    "MDM": "MDM",
}
COLOUR = {"SCA-FBTS": TEAL, "Handcrafted features + RF": GOLD,
          "TinySleepNet-inspired CNN": BLUE, "DeepSleepNet-inspired CNN": LBLUE,
          "CNN–Transformer": SLATE, "Riemannian TS": GREY1, "MDM": GREY2}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": "#a4b0b7", "axes.linewidth": .65,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelsize": 8,
    "axes.titlesize": 9, "axes.titleweight": "bold", "lines.linewidth": 1.1,
})


def label(ax, tag, x=-.02, ha="right"):
    """Bold panel label such as '(a)' placed just outside the top-left corner of the axes."""
    ax.text(x, 1.03, tag, transform=ax.transAxes, ha=ha, va="bottom", fontsize=9, fontweight="bold")


def save(fig, stem):
    """Save a 190 mm wide PDF, check its size and write a PNG preview elsewhere."""
    assert abs(fig.get_figwidth() - WIDTH) < 1e-6, fig.get_figwidth()
    FIG.mkdir(parents=True, exist_ok=True)
    pdf = FIG / f"{stem}.pdf"
    fig.savefig(pdf, facecolor="white", metadata={"Title": stem.replace("_", " "), "Creator": "Matplotlib"})
    PREVIEW.mkdir(parents=True, exist_ok=True)
    png = PREVIEW / f"{stem}.png"  # preview only: kept out of the figures directory
    fig.savefig(png, dpi=600 if stem in {"fig1_workflow", "fig9_hypnogram"} else 110, facecolor="white")
    plt.close(fig)
    size = pdf.stat().st_size
    assert size > 10_000, f"{pdf.name} is only {size} bytes"
    print(f"{pdf}  {size/1024:.1f} KB  (preview {png})")
    return pdf


def fmt_pct(p):
    return "<0.1" if 0 < p < .05 else f"{p:.1f}"




# ----------------------------------------------------------------------------- Fig. 1
def draw_workflow():
    """Figure 1. Illustrative shapes only; the recording example is in Fig. 4."""
    W, H = 7.48 * 72, 279.0
    ink, teal, navy = "#172f40", "#006f6c", "#375f89"
    edge, pale, light = "#b5cdcb", "#f1f7f6", "#c1e1db"
    fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")

    def canvas(x, y, w, h, name):
        a = fig.add_axes((x/W, 1-(y+h)/H, w/W, h/H), label=name)
        a.set(xlim=(0, w), ylim=(h, 0))
        a.set_axis_off()
        return a

    def rect(a, x, y, w, h, bg, border="none", r=2.2, lw=.65, **kw):
        a.add_patch(patches.FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
            edgecolor=border, facecolor=bg, lw=lw, clip_on=False, **kw))

    def txt(a, x, y, s, size=7.3, bold=False, align="center", color=ink):
        return a.text(x, y, s, ha=align, va="center", fontsize=size,
                      fontfamily=["DejaVu Sans", "sans-serif"], fontweight="bold" if bold else "normal",
                      color=color, linespacing=1.28)

    def line(a, xx, yy, color=ink, lw=.85, **kw):
        a.plot(xx, yy, color=color, lw=lw, solid_capstyle="round", **kw)

    def arrow(a, x, y, right, color=ink):
        a.add_patch(patches.FancyArrowPatch(
            (x, y), (right, y), arrowstyle="-|>,head_width=2.2,head_length=3.2",
            mutation_scale=1, color=color, linewidth=1.0, shrinkA=0, shrinkB=0,
            clip_on=False))

    def wave(a, x, y, width, height, noisy=False):
        t = np.linspace(0, 1, 210)
        signal = (.63*np.sin(4*np.pi*t) + .25*np.sin(12*np.pi*t + .7)
                  + .12*np.cos(17*np.pi*t))
        if noisy:
            signal += .24*np.sin(144*np.pi*t) + .25*np.cos(79*np.pi*t + 1.3)
        line(a, x + t*width, y + height*signal, navy if noisy else teal,
             .67 if noisy else 1.05)

    base = canvas(0, 0, W, H, "layout")
    txt(base, 4, 10.8, "(a)  SCA-FBTS processing pipeline", 10.4, True, "left")
    txt(base, W-4, 11, "Model fitting uses training data only", 7.65, align="right")
    txt(base, 4, 156, "(b)  Experimental design", 10.4, True, "left")
    y0, height = 26, 110
    for i, (name, n) in enumerate([("Sleep-EDF", 2), ("ISRUC-Sleep", 6), ("DREAMS", 2)]):
        top = y0 + 38*i
        rect(base, 4, top, 71, 34, "white", edge, r=3)
        txt(base, 39.5, top+11, name, 8.2, True)
        txt(base, 39.5, top+23, f"{n} derivations", 7.3)
        line(base, [75, 83], [top+17]*2)
    line(base, [83, 83], [43, 119])
    arrow(base, 83, 81, 93)

    left, gap = 94, 11
    w = (W-4-left-5*gap)/6
    c = w/2
    stages = [
        ("Common grid", "0.5–30 Hz\n100 Hz\n30-s epochs"),
        ("Filter bank", "8 fixed bands\nDelta to\nhigh beta"),
        ("Covariance", "OAS per band\nC × C SPD\nmatrix"),
        ("Tangent map", "Fréchet mean\nConcatenate\nANOVA filter"),
        ("RBF-SVM", "Class weights\nFive sleep\nstages"),
        ("Smoothing", "3-epoch mean\nwith N1\nprotection")]
    top_axes = []
    for i, (title, subtitle) in enumerate(stages):
        x = left + i*(w+gap)
        a = canvas(x, y0, w, height, "step_"+str(i))
        top_axes.append(a)
        rect(a, 0, 0, w, height, pale, edge, r=3.4)
        txt(a, c, 61, title, 7.8, True)
        txt(a, c, 86.5, subtitle, 7.3)
        if i < 5:
            arrow(base, x+w+1.1, 81, x+w+gap-1.0)
    a = top_axes[0]
    for dx in (-16, -8, 0, 8, 16):
        line(a, [c+dx]*2, [10, 45], edge, .45)
    for yy in (15, 23, 31, 39):
        line(a, [c-22, c+22], [yy]*2, edge, .45)
    wave(a, c-22, 27, 44, 16)

    a = top_axes[1]
    t = np.linspace(0, 1, 195)
    for i in range(8):
        line(a, c-21+42*t, 10+5*i+1.6*np.sin(2*np.pi*(1.5+i)*t),
             teal if i < 4 else navy, .78)
    a = top_axes[2]
    # A schematic square matrix. C varies with the derivations retained.
    shades = [teal, "#61aaa4", "#96c8c3", "#b6dcd6", "#cde5df", "#dbeae8"]
    for i in range(6):
        for j in range(6):
            rect(a, c-19+6.5*j, 8.5+6.5*i, 5.9, 5.9, shades[abs(i-j)], r=.18)

    # A curve and the tangent at its reference point are a geometric analogy.
    a = top_axes[3]
    u = np.linspace(-22, 22, 100)
    line(a, c+u, 21-.22*u+.031*u**2, teal, 1.5)
    line(a, [c-23, c+23], [21+.22*23, 21-.22*23], ink, 1)
    a.plot(c, 21, "o", ms=4, color=ink)
    for u0 in [-16.5, 17.5]:
        y1 = 21 - .22*u0+.031*u0**2
        line(a, [c+u0]*2, [21-.22*u0, y1], navy, .8, ls=(0,(1.5,1.3)))
        a.plot(c+u0, y1, "o", ms=3.5, color=teal)

    # Stylised five-way classification, not observed embeddings or test data.
    a = top_axes[4]
    for xx, yy, symbol, col in [(-13, 13, "o", teal), (12, 13, "s", navy),
                                (0, 27, "^", "#995421"), (-14, 40, "D", navy),
                                (13, 40, "v", teal)]:
        a.plot(c+xx+np.array([-3.2, 2, 3.3, -1.7]), yy+np.array([-1.3,-3,1.6,3]),
               marker=symbol, ls="none", ms=2.9, mew=0, color=col)
    for sy in (1, -1):
        xx = np.linspace(-20,20,120)
        line(a, c+xx, 27+sy*(11*np.cos(xx*np.pi/40)), ink, .67, ls=(0,(2,1.25)))
        line(a, [c+sy*20,c+sy*25],[27,27],ink,.67,ls=(0,(2,1.25)))
        line(a, [c, c+sy*1.1, c], [27+sy*11, 27+sy*15, 27+sy*19], ink, .67,
             ls=(0,(2,1.25)))
    a = top_axes[5]
    for i, stage in enumerate(["W", "N1", "N2"]):
        x = c-25.5+17.5*i
        rect(a, x, 11, 16, 15, teal if i==1 else "white", teal if i==1 else edge, r=1.6)
        txt(a, x+8, 18.5, stage, 7.05, i==1, color="white" if i==1 else ink)
    line(a, [c, c], [27, 30.5], teal)
    a.add_patch(patches.Polygon([(c-2.5,30),(c+2.5,30),(c,33)], fc=teal))
    rect(a, c-8, 34.5, 16, 14, teal, r=1.6)
    txt(a, c, 41.5, "N1", 7.1, True, color="white")

    # Each lower panel describes a separate comparison, with no flow between them.
    bottom_axes = []
    axes = [
        ("Algorithms", "6 baselines\nSubject-wise 5-fold CV\nPaired Wilcoxon test"),
        ("Ablation", "Arms A–G\nPrespecified contrasts\nSleep-EDF only"),
        ("Frequency bands", "Leave one band out\nor use one band alone\n2 EEG derivations"),
        ("Derivations", "Leave one derivation out\nor use a single lead\n6, 5, 2 or 1 derivations"),
        ("Stress tests", "")]
    bw = (W-8-4*6.0)/5
    d = bw/2
    for i, (title, sub) in enumerate(axes):
        a = canvas(4+i*(bw+6), 171, bw, 104, "evaluation_"+str(i))
        bottom_axes.append(a)
        rect(a, 0, 0, bw, 104, "#f4f7fa", "#becedc", r=3.4)
        txt(a, d, 12, title, 8.45, True)
        if sub:
            txt(a, d, 80.5, sub, 7.3)
    a = bottom_axes[0]
    def net(layers):
        for prev, nxt in zip(layers, layers[1:]):
            for x1,y1 in prev:
                for x2,y2 in nxt:
                    line(a, [x1,x2], [y1,y2], "#7693a5", .62)
        for j, layer in enumerate(layers):
            for x1,y1 in layer:
                a.plot(x1, y1, "o", ms=3.6, color=teal if j==1 else ink)
    net([[(d-22, 26)], [(d-31, 39), (d-13, 39)]])
    for offset in (-31, -13):
        net([[(d+offset,39)],[(d+offset-4.8,52),(d+offset+4.8,52)]])
    net([[(d+z,y) for y in ys] for z,ys in [
        (8, [27,39,51]), (22, [27,39,51]), (36, [33,45])]])
    a = bottom_axes[1]
    rect(a, d-41, 29, 45.6, 18, light, r=1.8)
    rect(a, d+6.5, 29, 34.4, 18, "#cedfed", r=1.8)
    for i, name in enumerate("ABCDEFG"):
        txt(a, d-35.25+11.75*i, 38, name, 7.45, True)
    line(a, [d-40,d+4],[51,51],teal,1.45)
    line(a, [d+7,d+40],[51,51],navy,1.45)
    a = bottom_axes[2]
    for i in range(8):
        for j in range(2):
            use = (i != 3) if j == 0 else (i == 3)
            rect(a, d-37.0+9.5*i, 26+16*j, 7.6, 11.2, (teal if j==0 else navy) if use else "white",
                 "none" if use else "#839caa", r=1, ls="-" if use else (0,(1.6,1.2)))
    a = bottom_axes[3]
    a.add_patch(patches.Circle((d, 40), 17, fill=False, ec=ink, lw=1))
    line(a, [d-3,d,d+3],[23,20,23],ink,.85)
    for i in range(3):
        for j in (-1,1):
            xx, yy = d+j*6.8, 30.7+9.2*i
            missing = (i==1 and j==-1)
            a.add_patch(patches.Circle((xx,yy), 2.65, facecolor="white" if missing else teal,
                        edgecolor=navy if missing else "none", lw=.8, ls=(0,(1.4,1)) if missing else "-"))
    a = bottom_axes[4]
    wave(a, d-41, 31, 30, 8)
    arrow(a, d-7, 31, d+7)
    wave(a, d+11, 31, 30, 8, True)
    txt(a, d, 51.5, "Nominal SNR\n20 / 10 / 5 dB")
    line(a, [9,bw-9], [66,66], "#bdcdda", .6)
    txt(a, d, 76, "Direct transfer", 7.45, True)
    txt(a, d-9, 91, "Sleep-EDF", 7.2, align="right")
    arrow(a, d-5.5,91,d+6.5)
    txt(a, d+10.5, 91, "ISRUC", 7.2, align="left")
    return fig


def workflow():
    """Rebuild the first figure only. Optional QA is independent of the data figures."""
    fig = draw_workflow()
    PREVIEW.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    for key, n in (("step_", 6), ("evaluation_", 5)):
        axes = [ax for ax in fig.axes if ax.get_label().startswith(key)]
        assert len(axes) == n
        boxes = np.array([ax.get_window_extent().bounds for ax in axes]) * 72 / fig.dpi
        np.testing.assert_allclose(np.ptp(boxes[:, 1:], axis=0), 0, atol=1.5)
        np.testing.assert_allclose(np.ptp(np.diff(boxes[:, 0])), 0, atol=1.5)
        if "audit_panel_alignment" in sys.modules:
            from audit_panel_alignment import require_matplotlib_panel_alignment
            ids = [ax.get_label() for ax in axes]
            require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=ids, row_groups=[ids],
                                               json_out=PREVIEW / (key+"alignment.json"))
    with matplotlib.rc_context({"svg.fonttype": "none", "svg.hashsalt": "brb-fig1"}):
        fig.savefig(PREVIEW / "fig1_workflow.svg", metadata={"Date": None})
    save(fig, "fig1_workflow")


# ----------------------------------------------------------------------------- Fig. 3
# 2026-12-21: matrices recomputed from the full-model OOF predictions (REF_OOF files),
# so Fig. 3 and Supplementary Table S1 share one archive with the band/channel analyses.
OOF_JSON = {"sleep_edf": RESULTS / "common/oof_confusion_matrices/sleep_edf_oof_confusion_20261123_093032_full.json",
            "isruc": RESULTS / "common/oof_confusion_matrices/isruc_oof_confusion_20261201_041950_full.json",
            "dreams": RESULTS / "common/oof_confusion_matrices/dreams_oof_confusion_20261201_041950_full.json"}
DS_TITLE = {"sleep_edf": "(a) Sleep-EDF", "isruc": "(b) ISRUC-Sleep", "dreams": "(c) DREAMS"}


def load_confusion(ds):
    """Return the SCA-FBTS pooled OOF confusion matrix stored in the JSON audit file."""
    path = OOF_JSON[ds]
    if not path.exists():
        raise FileNotFoundError(f"Fig. 3: missing {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert tuple(doc["stage_order"]) == STAGES, doc["stage_order"]
    key = [k for k in doc["models"] if "SCA-FBTS" in k]
    assert len(key) == 1, key
    m = doc["models"][key[0]]
    cm = np.asarray(m["confusion_matrix"], dtype=int)
    assert cm.shape == (5, 5) and cm.sum() == m["n_epochs"]
    return cm, m


def confusion():
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 3.5))
    fig.subplots_adjust(left=.085, right=.985, bottom=.34, top=.9, wspace=.22)
    cmap = LinearSegmentedColormap.from_list("stages", ["#f3f6f5", "#afd6cc", "#459487", "#13574f"])
    print("\nFig. 3 pooled OOF confusion matrices (SCA-FBTS)")
    for k, ds in enumerate(OOF_JSON):
        cm, m = load_confusion(ds)
        pct = cm / cm.sum(1)[:, None] * 100
        acc, mf1 = cm.trace() / cm.sum(), stage_f1(cm).mean()
        print(f"  {ds:9s} n={cm.sum():,}  acc={acc:.4f} (file {m['accuracy']})  "
              f"macro-F1={mf1:.4f} (file {m['macro_f1']})  N1 F1={stage_f1(cm)[1]:.4f}")
        a = ax[k]
        im = a.imshow(pct, cmap=cmap, vmin=0, vmax=100)
        for i, j in np.ndindex(cm.shape):
            a.text(j, i, fmt_pct(pct[i, j]), ha="center", va="center", fontsize=7.4,
                   color="white" if pct[i, j] > 59 else INK, fontweight="bold" if i == j else "normal")
        a.add_patch(patches.Rectangle((-.49, .51), 4.98, .98, fill=False, ec=GOLD, lw=1.0))
        a.set(xticks=range(5), yticks=range(5), xticklabels=STAGES,
              yticklabels=STAGES if k == 0 else [""] * 5)
        a.tick_params(axis="both", length=0, pad=3, labelsize=7.5)
        for spine in a.spines.values():
            spine.set_visible(False)
        a.set_title(DS_TITLE[ds], fontsize=9, pad=5)
        a.set_xlabel("Predicted stage", fontsize=8, labelpad=2)
        if k == 0:
            a.set_ylabel("Reference stage", fontsize=8)
        a.text(.5, -.235, f"n = {cm.sum():,} epochs\nacc {acc:.4f}; macro-F1 {mf1:.4f}",
               transform=a.transAxes, ha="center", va="top", fontsize=7.5, linespacing=1.35)
    cb = fig.colorbar(im, cax=fig.add_axes([.30, .085, .44, .025]), orientation="horizontal",
                      ticks=[0, 25, 50, 75, 100])
    cb.ax.tick_params(length=2, labelsize=7, pad=1)
    cb.set_label("Percentage of epochs with each reference stage", fontsize=7.8, labelpad=2)
    save(fig, "fig3_confusion")


# ----------------------------------------------------------------------------- Fig. 7
NOISE_CSV = RESULTS / "common/noise_robustness_results_20261119_133548.csv"
SNR_CSV = RESULTS / "common/noise_snr_measured_20261127_140333.csv"
MARKER = {"SCA-FBTS": "o", "Handcrafted features + RF": "s", "TinySleepNet-inspired CNN": "^",
          "DeepSleepNet-inspired CNN": "D", "CNN–Transformer": "v"}


def noise():
    if not NOISE_CSV.exists():
        raise FileNotFoundError(f"Fig. 7: missing {NOISE_CSV}")
    df = pd.read_csv(NOISE_CSV)
    df["name"] = df.algorithm.map(DISPLAY)
    assert df.name.notna().all(), sorted(df.algorithm.unique())
    levels = ["clean", "low", "medium", "high"]
    nominal = {"clean": np.nan, "low": 20.0, "medium": 10.0, "high": 5.0}
    realised = {20.0: 16.96, 10.0: 6.72, 5.0: 1.16}  # nominal -> realised dB (manuscript)
    if SNR_CSV.exists():  # confirm the realised values from the measurement file
        snr = pd.read_csv(SNR_CSV).query("seed == 'pooled'").set_index("snr_nominal_db")
        for nom, real in realised.items():
            assert round(float(snr.loc[nom, "mean"]), 2) == real, (nom, snr.loc[nom, "mean"])
    else:
        print("  (SNR measurement file absent; realised SNR labels taken from the manuscript values)")
    metrics = [("accuracy", "Accuracy (%)", 100), ("kappa", "Cohen's $\\kappa$", 1), ("macro_f1", "Macro-F1 (%)", 100)]
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 3.25))
    fig.subplots_adjust(left=.075, right=.99, bottom=.36, top=.80, wspace=.30)
    for k, (metric, ylab, scale) in enumerate(metrics):
        a = ax[k]
        for name in [DISPLAY[k] for k in ("SCA-FBTS", "HandcraftedFeatures+RF", "TinySleepNet",
                                          "DeepSleepNet", "SSC-SleepNet")]:
            g = df[df.name == name].set_index("noise_level").loc[levels]
            x = np.arange(4)
            assert np.all(np.isnan(g.snr_db.to_numpy()) | (g.snr_db.to_numpy() == [nominal[l] for l in levels]))
            top = name == "Handcrafted features + RF"  # nearly coincident with SCA-FBTS: draw dashed on top
            a.errorbar(x, g[f"{metric}_mean"] * scale, yerr=g[f"{metric}_std"] * scale, color=COLOUR[name],
                       marker=MARKER[name], ms=4, lw=1.3 if name == "SCA-FBTS" else 1.1, capsize=1.5, elinewidth=.6,
                       markeredgewidth=.6, ls="--" if top else "-", mfc="white" if top else COLOUR[name],
                       zorder=4 if top else 3 if name == "SCA-FBTS" else 2)
        a.set_xticks(range(4), ["Clean", "20 dB", "10 dB", "5 dB"])
        a.set_xlim(-.3, 3.3)
        a.set_ylabel(ylab, fontsize=8)
        a.grid(axis="y", color="#e3e8ea", lw=.5)
        a.set_axisbelow(True)
        top = a.secondary_xaxis("top")
        top.set_xticks([1, 2, 3], ["16.96", "6.72", "1.16"])
        top.tick_params(length=2, labelsize=7, pad=2)
        for sp in top.spines.values():
            sp.set_visible(False)
        if k == 1:
            top.set_xlabel("Realised SNR (dB)", fontsize=7.5, labelpad=3)
        label(a, "(%s)" % "abc"[k], x=-.075 if k == 0 else -.05, ha="right")
    order = ["SCA-FBTS", "Handcrafted features + RF", "TinySleepNet-inspired CNN",
             "DeepSleepNet-inspired CNN", "CNN–Transformer"]
    handles = [Line2D([], [], color=COLOUR[n], marker=MARKER[n], ms=4, lw=1.2,
                      ls="--" if n == "Handcrafted features + RF" else "-",
                      mfc="white" if n == "Handcrafted features + RF" else COLOUR[n]) for n in order]
    fig.legend(handles, order, loc="lower center", bbox_to_anchor=(.5, .0), ncol=5, fontsize=7.2,
               handlelength=1.6, columnspacing=1.1, handletextpad=.5)
    save(fig, "fig7_noise")



# ----------------------------------------------------------------------------- Fig. 8
EFF_CSV = RESULTS / "common/fig_efficiency_input_sleepedf_20261202.csv"
CANDIDATES = [(7, 6, "left", "bottom"), (7, -6, "left", "top"), (-7, 6, "right", "bottom"), (-7, -6, "right", "top"),
              (0, 9, "center", "bottom"), (0, -10, "center", "top"), (11, 0, "left", "center"), (-11, 0, "right", "center"),
              (8, 12, "left", "bottom"), (8, -12, "left", "top"), (-8, 12, "right", "bottom"), (-8, -12, "right", "top"),
              (0, 24, "center", "bottom"), (0, -25, "center", "top"), (0, 30, "center", "bottom"), (0, -31, "center", "top"),
              (16, 0, "left", "center"), (-16, 0, "right", "center"), (10, 20, "left", "bottom"), (-10, 20, "right", "bottom"),
              (10, -20, "left", "top"), (-10, -20, "right", "top")]


def _overlap(b1, b2):
    return max(0, min(b1.x1, b2.x1) - max(b1.x0, b2.x0)) * max(0, min(b1.y1, b2.y1) - max(b1.y0, b2.y0))


def label_points(ax, fig, x, y, yerr, names, texts, sizes, order):
    """Annotate every point with its display name at the first non-overlapping offset (display space)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pt = fig.dpi / 72
    pts = [ax.transData.transform((xi, yi)) for xi, yi in zip(x, y)]
    lo = [ax.transData.transform((xi, yi - e))[1] for xi, yi, e in zip(x, y, yerr)]
    hi = [ax.transData.transform((xi, yi + e))[1] for xi, yi, e in zip(x, y, yerr)]
    frame = ax.get_window_extent(r)
    placed = []
    for i in order:
        best = None
        for dx, dy, ha, va in CANDIDATES:
            ann = ax.annotate(texts[i], (x[i], y[i]), xytext=(dx, dy), textcoords="offset points",
                              ha=ha, va=va, fontsize=7, linespacing=1.1, color=COLOUR[names[i]])
            pad = 2 * pt
            bb = Bbox(ann.get_window_extent(r).get_points() + np.array([[-pad, -pad], [pad, pad]]))
            inside = frame.containsx(bb.x0) and frame.containsx(bb.x1) and frame.containsy(bb.y0) and frame.containsy(bb.y1)
            score = 0 if inside else 1e6
            for pb in placed:
                score += _overlap(bb, pb)
            for j, (px, py) in enumerate(pts):  # markers and error bars, including the point's own bar
                rad = np.sqrt(sizes[j]) / 2 * pt + 2 * pt
                score += _overlap(bb, Bbox([[px - rad, min(lo[j], py) - rad], [px + rad, max(hi[j], py) + rad]]))
            ann.remove()
            if score == 0:
                best = (score, dx, dy, ha, va)
                break
            if best is None or score < best[0]:
                best = (score, dx, dy, ha, va)
        dx, dy, ha, va = best[-4:]
        ann = ax.annotate(texts[i], (x[i], y[i]), xytext=(dx, dy), textcoords="offset points",
                          ha=ha, va=va, fontsize=7, linespacing=1.1, color=COLOUR[names[i]])
        placed.append(ann.get_window_extent(r))


def efficiency():
    if not EFF_CSV.exists():
        raise FileNotFoundError(f"Fig. 8: missing {EFF_CSV}")
    df = pd.read_csv(EFF_CSV)
    df["name"] = df.algorithm.map(DISPLAY)
    assert df.name.notna().all() and len(df) == 7, df
    order = list(df.algorithm.map(lambda s: ["SCA-FBTS", "HandcraftedFeatures+RF", "TinySleepNet", "DeepSleepNet",
                                             "SSC-SleepNet", "RiemannTangentSpace", "MDM"].index(s)))
    df = df.iloc[order].reset_index(drop=True)
    # 2026-12-22 来源：第四轮复核——深度模型 (5 seed × 5 fold = 25 runs) 的 accuracy 均值与样本 SD
    # 均取自逐折表 results/phase2/fair_baseline/sleep_edf/20261123_093953/per_fold_metrics.csv
    # (std ddof=1)，与 Table 2 同一估计量；单种子行沿用五折汇总 CSV (population SD)。
    # 公开绘图输入 CSV (fig_efficiency_input_sleepedf_20261202.csv) 的 accuracy_std 已同步更新。
    per_fold = pd.read_csv(FAIR / "per_fold_metrics.csv")
    deep = df.algorithm.isin(["TinySleepNet", "DeepSleepNet", "SSC-SleepNet"]).to_numpy()
    g = per_fold.groupby("algo").accuracy
    df.loc[deep, "accuracy_mean"] = df.loc[deep, "algorithm"].map(g.mean())
    df.loc[deep, "accuracy_std"] = df.loc[deep, "algorithm"].map(g.std(ddof=1))
    acc, sd = df.accuracy_mean.to_numpy() * 100, df.accuracy_std.to_numpy() * 100
    size, ttime = df.model_size_mb_mean.to_numpy(), df.train_time_mean.to_numpy()
    lsize = np.log10(size)
    ms = 16 + 44 * (lsize - lsize.min()) / (lsize.max() - lsize.min())  # area ∝ log(model size) in (b)
    texts = [n.replace("Handcrafted features + RF", "Handcrafted features\n+ RF")
              .replace("DeepSleepNet-inspired CNN", "DeepSleepNet\ninspired CNN") for n in df.name]  # 2026-12-21 窄版换行，避让 panel (b) SCA-FBTS 点
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 3.6))
    fig.subplots_adjust(left=.085, right=.985, bottom=.21, top=.88, wspace=.22)
    print("\nFig. 8 efficiency (Sleep-EDF): name, acc %, size MiB, train s/fold")
    for i, row in df.iterrows():
        print(f"  {row['name']:26s} {acc[i]:6.2f} ± {sd[i]:.2f}  {size[i]:10.5f}  {ttime[i]:9.1f}")
    for k, (xs, xlabel, ss) in enumerate([(size, "Model size estimate (MiB)", np.full(7, 30)),
                                          (ttime, "Training time per CV fold (s)", ms)]):
        a = ax[k]
        for i, name in enumerate(df.name):
            a.errorbar(xs[i], acc[i], yerr=sd[i], fmt="none", ecolor=COLOUR[name], elinewidth=.6, capsize=1.5, zorder=2)
            a.scatter(xs[i], acc[i], s=ss[i], color=COLOUR[name], edgecolors="white", linewidths=.5, zorder=3)
        a.set_xscale("log")
        a.set_xlim((3e-4, 5e3) if k == 0 else (25, 2.5e5))
        a.set_ylim(.39 * 100, .85 * 100)
        a.set_xlabel(xlabel, fontsize=8)
        a.grid(color="#e8ecee", lw=.5, which="major")
        a.set_axisbelow(True)
        label(a, "(%s)" % "abc"[k], x=-.12 if k == 0 else -.02)
        label_points(a, fig, xs, acc, sd, list(df.name), texts, ss, range(7))
    ax[0].set_ylabel("Accuracy on Sleep-EDF (%)", fontsize=8)
    save(fig, "fig8_efficiency")



# ----------------------------------------------------------------------------- Fig. 4 (legacy key fig9)
def example_record():
    """Median-macro-F1 Sleep-EDF recording (SCA-FBTS, seed 42) with the matching OOF predictions."""
    records = pd.read_csv(FAIR / "per_subject_metrics.csv")
    scores = records[(records.algo == "SCA-FBTS-full") & (records.seed == 42)]
    assert scores.record_id.nunique() == len(scores) == 135
    dist = (scores.macro_f1 - scores.macro_f1.median()).abs()
    closest = scores[dist == dist.min()]
    assert len(closest) == 1
    case = closest.iloc[0]
    record = str(case.record_id)
    tl_path = AUDIT / f"{record}_timeline.json"
    sca_path = FAIR / "predictions/SCA-FBTS-full_seed42.npz"
    tiny_path = FAIR / "predictions/TinySleepNet_seed42.npz"
    missing = [str(p) for p in (tl_path, sca_path, tiny_path) if not p.exists()]
    if missing:
        raise FileNotFoundError("Fig. 4: missing inputs: " + "; ".join(missing))
    timeline = json.loads(tl_path.read_text(encoding="utf-8"))
    assert timeline["record_id"] == record
    starts, labels = [], []
    for t0, n, lab in timeline["runs"]:
        starts.extend(range(t0, t0 + 30 * n, 30))
        labels.extend([lab] * n)
    starts, labels = np.array(starts), np.array(labels)
    assert np.all(np.diff(starts) >= 30)
    with np.load(sca_path, allow_pickle=False) as z:
        assert str(z["algo"]) == "SCA-FBTS-full"
        assert set(z["fold"][z["subject"] == case.subject]) == {case.fold}
        ids = z["record_id"].astype(str)
        idx = ids == record
        y, p_sca = z["y_true"][idx], z["y_pred"][idx]
        assert set(z["subject"][idx].astype(str)) == {str(case.subject)} and int(z["seed"]) == 42
    with np.load(tiny_path, allow_pickle=False) as z:
        assert str(z["algo"]) == "TinySleepNet"
        assert set(z["fold"][z["subject"] == case.subject]) == {case.fold}
        idx_t = z["record_id"].astype(str) == record
        assert np.array_equal(z["y_true"][idx_t], y) and idx_t.sum() == idx.sum() and int(z["seed"]) == 42
        assert set(z["subject"][idx_t]) == {case.subject}
        p_tiny = z["y_pred"][idx_t]
    tiny_row = records.loc[(records.algo == "TinySleepNet") &
                             (records.seed == 42) & (records.record_id == record)]
    assert len(tiny_row) == 1 and tiny_row.iloc[0].fold == case.fold
    np.testing.assert_allclose((y == p_tiny).mean(), tiny_row.iloc[0].accuracy)
    np.testing.assert_array_equal(labels, y)
    assert len(y) == case.n_epochs == timeline["scored_epochs"]
    cm = matrix(y, p_sca)
    np.testing.assert_allclose([cm.trace() / cm.sum(), stage_f1(cm).mean(), stage_f1(cm)[1]],
                               [case.accuracy, case.macro_f1, case.stage_N1_f1])
    gaps = np.flatnonzero(np.diff(starts) > 30)
    chosen = None
    for i in range(1, len(y) - 1):  # first reference W -> N1 -> N2 sequence
        if y[i - 1] != 0 or y[i] != 1 or starts[i] != starts[i - 1] + 30:
            continue
        j = i + 1
        while j < len(y) and y[j] == 1 and starts[j] == starts[j - 1] + 30:
            j += 1
        if j < len(y) and y[j] == 2 and starts[j] == starts[j - 1] + 30:
            chosen = i
            break
    assert chosen is not None
    onset = int(starts[chosen])
    window = (starts >= onset - 300) & (starts < onset + 300)
    assert window.sum() == 20 and np.all(np.diff(starts[window]) == 30)
    return dict(record=record, subject=str(case.subject), starts=starts, y=y, sca=p_sca, tiny=p_tiny,
                gaps=gaps, onset=onset, window=window,
                acc_sca=float((y == p_sca).mean()), acc_tiny=float((y == p_tiny).mean()))


def hypnogram():
    """Manuscript Figure 4, with the historical filename fig9_hypnogram."""
    ex = example_record()
    t, y, local = ex["starts"], ex["y"], ex["window"]
    # Label IDs are W, N1, N2, N3, REM. Reorder their vertical positions only.
    level = np.array([4, 2, 1, 0, 3])
    traces = [("Reference", y, INK), ("SCA-FBTS", ex["sca"], TEAL),
              ("TinySleepNet-\ninspired CNN", ex["tiny"], BLUE)]
    x = (t[local] - ex["onset"]) / 60
    dt = 0.5
    centres = x + dt / 2
    ref_n1 = y[local] == 1
    pred_n1 = ex["sca"][local] == 1
    missed, extra = ref_n1 & ~pred_n1, ~ref_n1 & pred_n1
    transitions = np.diff(np.r_[0, ref_n1.astype(int), 0])
    edges = np.r_[x, x[-1]+dt]
    spans = list(zip(edges[np.flatnonzero(transitions == 1)],
                     edges[np.flatnonzero(transitions == -1)]))
    assert np.isclose(sum(stop-start for start, stop in spans), dt * ref_n1.sum())
    # The overview preserves the original elapsed time, including unscored gaps.
    zoom_start, zoom_stop = int(t[local][0]), int(t[local][-1] + 30)
    zoom_mid = (zoom_start + zoom_stop) / 7200
    gap_start = (t[ex["gaps"]] + 30) / 3600
    gap_sec = np.diff(t)[ex["gaps"]] - 30
    fig = plt.figure(figsize=(WIDTH, 6.55), facecolor="white")
    height = fig.get_figheight()*72
    left, right = 118, WIDTH*72-10
    def row(upper, tag):
        return fig.add_axes((left/(WIDTH*72), 1-(upper+49)/height,
                             (right-left)/(WIDTH*72), 49/height), label=tag)
    full = [row(45+55*k, "full"+str(k)) for k in range(3)]
    zoom = [row(277+55*k, "detail"+str(k)) for k in range(3)]
    def at(xpt, ypt, text, size=8.2, color=INK, bold=False, align="left"):
        return fig.text(xpt/(WIDTH*72), 1-ypt/height, text, va="center", ha=align,
                        fontsize=size, fontweight="bold" if bold else "normal",
                        color=color, linespacing=1.15)

    at(4, 10, "(a)  Full scored interval", 10.5, bold=True)
    at(right, 10, f"Sleep-EDF   /   {ex['record']}   /   {len(y):,} scored epochs",
       8.4, align="right")
    at(4, 250, "(b)  First reference W–N1–N2 transition", 10.5, bold=True)
    at(right, 250, f"{zoom_start//60}–{zoom_stop//60} min after PSG start",
       8.4, align="right")
    shade, focus = "#dfebf7", "#f6d69a"
    grid = "#cbd6df"
    for k, (name, values, color) in enumerate(traces):
        for close, ax in enumerate((full[k], zoom[k])):
            ax.set_ylim(-.43, 4.43)
            ax.set_yticks(range(5), ["N3", "N2", "N1", "REM", "W"])
            ax.tick_params(axis="y", labelsize=7.45, pad=4, length=0)
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=.43, color=grid)
            for side in ax.spines.values():
                side.set_visible(False)
            ax.tick_params(axis="x", length=0, labelbottom=False)
            centre = (277 if close else 45) + 55*k + 24.5
            count = np.count_nonzero((values[local] if close else values) == 1)
            detail = f"{count} N1 epoch" + ("" if count == 1 else "s")
            if not close and k:
                detail += f"\n{(values==y).mean():.2%} correct"
            at(left-30, centre-6-4.5*detail.count("\n"), name, 8.0, color, True, "right")
            at(left-30, centre+6+4.5*name.count("\n"), detail, 7.55, INK, align="right")
            if not close:
                ax.axvspan(zoom_start/3600, zoom_stop/3600, color=focus, lw=0, zorder=0)
                for i in np.split(np.arange(len(t)), ex["gaps"] + 1):
                    ax.step(np.r_[t[i], t[i[-1]]+30]/3600, level[np.r_[values[i], values[i[-1]]]],
                            where="post", color=color, lw=.73)
                for g in gap_start:
                    ax.axvline(g, color="#526272", ls=(0,(1.5,1.8)), lw=.83)
                ax.set_xlim(t[0]/3600, (t[-1]+30)/3600)
                ax.xaxis.set_major_locator(MultipleLocator(3))
            else:
                for a, b in spans:
                    ax.axvspan(a, b, color=shade, lw=0, zorder=0)
                ax.axvline(0, color="#586c80", ls=(0,(1.5,2)), lw=.8)
                ax.step(edges, level[np.r_[values[local], values[local][-1]]],
                        where="post", lw=1.38, color=color)
                ax.set_xlim(edges[0], edges[-1])
                ax.xaxis.set_major_locator(MultipleLocator(1))
    def note(when, label, shift, col):
        full[0].annotate(label, xy=(when, 1.01), xycoords=("data","axes fraction"),
                         xytext=(shift, 7), textcoords="offset points",
                         ha="center", va="bottom", color=col, fontsize=7.75,
                         arrowprops=dict(arrowstyle="-", lw=.85, color=col,
                                         shrinkA=1, shrinkB=0), annotation_clip=False)
    note(zoom_mid, "10-min window in (b)", 28, GOLD)
    for g, duration in zip(gap_start, gap_sec):
        note(g, f"{duration/60:g}-min gap", 0, "#475a6d")
    # Mark the actual SCA-FBTS prediction at each 30-s midpoint. A pale halo keeps
    # each symbol distinguishable from the step curve without shifting its time.
    py = level[ex["sca"][local]]
    zoom[1].scatter(centres[missed], py[missed], marker="v", s=38, color=TEAL,
                    linewidths=.8, edgecolor="white", zorder=5)
    for col, width in (("white", 3.15), (GOLD, 1.65)):
        zoom[1].scatter(centres[extra], py[extra], marker="x", s=28,
                        linewidths=width, color=col, zorder=6)
    for a, lab in [(full[-1], "Hours since the start of the PSG recording"),
                   (zoom[-1], "Minutes relative to the first reference N1 epoch in this sequence")]:
        a.spines["bottom"].set_visible(True)
        a.tick_params(axis="x", length=2.4, labelbottom=True, labelsize=7.8, pad=2)
        a.set_xlabel(lab, fontsize=8.25, labelpad=2)
    handles = [patches.Patch(facecolor=shade, edgecolor="#9eb9d5", lw=.5, label="Reference N1"),
               Line2D([], [], color=TEAL, marker="v", ls="", ms=5,
                      label=f"SCA-FBTS missed N1 ({missed.sum()})"),
               Line2D([], [], color=GOLD, marker="x", ls="", ms=5, mew=1.5,
                      label=f"SCA-FBTS false N1 ({extra.sum()})")]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=((left+right)/(2*WIDTH*72),
               1-265/height), ncol=3, borderpad=0, frameon=False, fontsize=7.8,
               handletextpad=.4, handlelength=1.45, columnspacing=2)
    fig.canvas.draw()
    # Compare all six plotting rectangles and both within-panel row spacings.
    boxes = np.array([ax.get_window_extent().bounds for ax in full+zoom]) * 72 / fig.dpi
    np.testing.assert_allclose(np.ptp(boxes[:, [0,2,3]], axis=0), 0, atol=1.5)
    np.testing.assert_allclose(np.diff(boxes[:, 1].reshape(2, 3), axis=1), -55, atol=1.5)
    print(f"Figure 4: {ex['record']} ({ex['subject']}), {len(y)} epochs, "
          f"accuracy {ex['acc_sca']:.4f} and {ex['acc_tiny']:.4f}, "
          f"detail {zoom_start}–{zoom_stop} s, N1 missed {missed.sum()}, false {extra.sum()}")
    save(fig, "fig9_hypnogram")


# -----------------------------------------------------------------------------
# ----------------------------------------------------------------------------- attribution figures (Fig. 2, 4, 5, 6)
# Data (downloaded from the workstation, 2026-12-18/19 runs):
#   results/common/brb_recheck/attribution_per_subject/*.csv  (subject-level metrics from the OOF files)
#   results/common/brb_recheck/band_stage_summary/20261221_085417/lobo_vs_full.csv
#   results/common/brb_recheck/cross_dataset_20261218_095451/ (transfer predictions, 18 ISRUC subjects)
# Fold SDs everywhere are sample SDs (ddof=1) from fold_stats_ddof1.csv, matching Tables 5-6.
ATTR = RESULTS / "common" / "brb_recheck" / "attribution_per_subject"
BAND_ORDER = ["delta", "low_theta", "high_theta", "low_alpha", "high_alpha", "sigma", "low_beta", "high_beta"]
BAND_LABELS = ["delta", "low theta", "high theta", "low alpha", "high alpha", "sigma", "low beta", "high beta"]
DATASETS = [("sleep_edf", "Sleep-EDF", 72), ("isruc", "ISRUC-Sleep", 39), ("dreams", "DREAMS", 27)]
STAGE_CSV = {"sleep_edf": "per_stage_f1_20261122_113150.csv", "isruc": "per_stage_f1_20261201_022313.csv",
             "dreams": "per_stage_f1_20261120_201038.csv"}
# OOF reference run of each database (the model of Table 2): used for subject-level dots and stage support.
REF_OOF = {"sleep_edf": RESULTS / "common/band_analysis_oof/sleep_edf/20261218_fast/oof/all_bands.npz",
           "isruc": RESULTS / "common/channel_analysis_oof/isruc/6ch/20261218_162957/oof/all_channels.npz",
           "dreams": RESULTS / "common/band_analysis_oof/dreams/20261218_095827/oof/all_bands.npz"}
REF_CONFIG = {"sleep_edf": "all_bands", "isruc": "all_channels", "dreams": "all_bands"}
BAND_SUBJECT = {ds: ATTR / f"{ds}_band_per_subject.csv" for ds in ("sleep_edf", "isruc", "dreams")}
PER_SUBJECT = {"sleep_edf": BAND_SUBJECT["sleep_edf"], "isruc": ATTR / "isruc_channel6ch_per_subject.csv",
               "dreams": BAND_SUBJECT["dreams"]}  # the Table-2 model of each database (Fig. 2 dots)
ISRUC_CHANNELS = ["F3-A2", "F4-A1", "C3-A2", "C4-A1", "O1-A2", "O2-A1"]


def stage_support(npz_path):
    """(subject -> set of stages with >= 1 reference epoch, majority-class share) from an OOF file."""
    z = np.load(npz_path, allow_pickle=True)
    y, s = z["y_true"], z["subject"].astype(str)
    return ({u: set(np.unique(y[s == u]).tolist()) for u in np.unique(s)},
            float(np.bincount(y).max() / len(y)))


def jitter(n, seed=0, width=.18):
    return np.random.default_rng(seed).uniform(-width, width, n)


def bars_with_dots(ax, x, height, dots, colour, width=.7, seed=0):
    """Bars = fold means; dots = individual subjects (one array of subject values per bar)."""
    ax.bar(x, height, width=width, color=colour, edgecolor=INK, linewidth=.5, zorder=2)
    for xi, vals in zip(x, dots):
        vals = np.asarray(vals, float)
        if len(vals):
            ax.scatter(xi + jitter(len(vals), seed), vals, s=5, color=INK, alpha=.35, linewidths=0, zorder=3)


def stage_f1_figure():
    """Fig. 2: per-stage F1 of seven algorithms on three databases. Lines = fold means of the
    per-stage tables (Sleep-EDF deep rows: 5 seeds x 5 folds, results/phase2/fair_baseline);
    dots = SCA-FBTS subject-level F1 from the attribution OOF files (subjects without the stage omitted)."""
    fold = pd.read_csv(FAIR / "per_fold_metrics.csv")
    deep = {a: np.array([fold[fold.algo == a][f"stage_{s}_f1"].mean() for s in STAGES]) * 100
            for a in ("TinySleepNet", "DeepSleepNet", "SSC-SleepNet")}
    np.testing.assert_allclose(deep["TinySleepNet"][:1], [91.43], atol=.005)  # Table S-stage-sleepedf
    order = ["TinySleepNet", "DeepSleepNet", "Handcrafted+RF", "SCA-FBTS", "SSC-SleepNet", "RiemannTangentSpace", "MDM"]

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.7), sharey=True)
    fig.subplots_adjust(left=.065, right=.995, top=.76, bottom=.17, wspace=.07)
    handles = {}
    for k, (ds, title, n) in enumerate(DATASETS):
        ax = axes[k]
        m = pd.read_csv(RESULTS / ds / STAGE_CSV[ds])
        for a in order:
            vals = deep[a] if (ds == "sleep_edf" and a in deep) else \
                np.array([m[(m.algorithm == a) & (m.stage == s)].mean_f1.iloc[0] for s in STAGES]) * 100
            name = DISPLAY[a]
            (line,) = ax.plot(range(5), vals, marker="o", ms=3, color=COLOUR[name], label=name,
                              lw=1.6 if a == "SCA-FBTS" else 1.0, zorder=3 if a == "SCA-FBTS" else 2)
            handles[name] = line
        ps = pd.read_csv(PER_SUBJECT[ds])
        ps = ps[ps.config == REF_CONFIG[ds]]
        ps = ps.set_index(ps.subject.astype(str))
        support, _ = stage_support(REF_OOF[ds])
        assert len(ps) == n and set(ps.index) <= set(support), (ds, len(ps), len(support))
        for i, s in enumerate(STAGES):
            vals = [r[f"F1_{s}"] * 100 for u, r in ps.iterrows() if i in support[u]]
            ax.scatter(i + jitter(len(vals), i, .1), vals, s=6, color=TEAL, alpha=.45, linewidths=0, zorder=4)
        ax.set_xticks(range(5)), ax.set_xticklabels(STAGES)
        ax.set_ylim(0, 100), ax.set_xlim(-.3, 4.3)
        ax.yaxis.set_major_locator(MultipleLocator(20))
        ax.set_title(f"{title} ($n={n}$)")
        if k == 0:
            ax.set_ylabel("Per-stage F1 (%)")
        label(ax, "abc"[k])
    dot = Line2D([], [], marker="o", ls="", color=TEAL, alpha=.6, ms=3, label="SCA-FBTS, individual subjects")
    fig.legend(list(handles.values()) + [dot], list(handles) + [dot.get_label()], loc="upper center",
               ncol=4, bbox_to_anchor=(.5, 1.0), columnspacing=1.2)
    save(fig, "fig2_stage_f1")


def bands_figure():
    """Fig. 4: band attribution. (a) LOBO accuracy change (full - reduced), bars = fold means of Table 5,
    dots = subjects; (b) band x stage F1 change; (c) single-band accuracy (fold mean +- subjects) with the
    all-band mean and the majority-class rate. Sources: band_stage_summary/20261221_085417/lobo_vs_full.csv,
    attribution_per_subject/fold_stats_ddof1.csv and *_band_per_subject.csv."""
    lobo = pd.read_csv(RESULTS / "common/brb_recheck/band_stage_summary/20261221_085417/lobo_vs_full.csv")
    stats = pd.read_csv(ATTR / "fold_stats_ddof1.csv")
    stats = stats[stats.analysis == "band"].set_index(["dataset", "config"])
    fig = plt.figure(figsize=(WIDTH, 7.85))
    # left=.105 (was .07): panel (d) band tick labels were clipped at the figure edge (review 2026-12-21)
    gs = fig.add_gridspec(3, 3, height_ratios=[1, .8, 1], hspace=.55, wspace=.22, left=.105, right=.93, top=.95, bottom=.1)
    heat = []
    for k, (ds, title, n) in enumerate(DATASETS):
        wide = pd.read_csv(BAND_SUBJECT[ds]).pivot(index="subject", columns="config", values="accuracy") * 100
        sub = lobo[lobo.dataset == ds].set_index("band_removed")
        # (a) leave-one-band-out
        ax = fig.add_subplot(gs[0, k])
        bars_with_dots(ax, np.arange(8), [-sub.loc[b, "d_acc_pp"] for b in BAND_ORDER],
                       [(wide["all_bands"] - wide[f"no_{b}"]).dropna().to_numpy() for b in BAND_ORDER], TEAL)
        ax.axhline(0, color=INK, lw=.6, zorder=1)
        ax.set_xticks(range(8)), ax.set_xticklabels(BAND_LABELS, fontsize=7.0, rotation=90)
        ax.tick_params(axis="x", length=0, pad=1)
        ax.set_title(title)
        ax.set_xlim(-.7, 7.7)
        if k == 0:
            ax.set_ylabel("Δ accuracy, full − LOBO (pp)")
        label(ax, "abc"[k])
        # (b) band x stage F1 change (sign flipped: positive = band contributes)
        ax = fig.add_subplot(gs[1, k])
        mat = np.array([[-sub.loc[b, f"dF1_{s}_pp"] for s in STAGES] for b in BAND_ORDER])
        im = ax.imshow(mat, cmap="RdBu_r", norm=SymLogNorm(linthresh=1, vmin=-25, vmax=25), aspect="auto")
        for i in range(8):
            for j in range(5):
                t = im.norm(mat[i, j])  # white text on the saturated cells
                ax.text(j, i, f"{mat[i, j]:+.1f}" if abs(mat[i, j]) >= .05 else "0.0", ha="center", va="center",
                        fontsize=7.1, color="white" if t > .75 or t < .25 else INK)
        ax.set_xticks(range(5)), ax.set_xticklabels(STAGES)
        ax.set_yticks(range(8))
        ax.set_yticklabels(BAND_LABELS if k == 0 else [])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        heat.append(ax)
        label(ax, "def"[k])
        # (c) single band
        ax = fig.add_subplot(gs[2, k])
        bars_with_dots(ax, np.arange(8), [stats.loc[(ds, f"only_{b}"), "accuracy_mean"] for b in BAND_ORDER],
                       [wide[f"only_{b}"].dropna().to_numpy() for b in BAND_ORDER], BLUE)
        full = stats.loc[(ds, "all_bands"), "accuracy_mean"]
        _, majority = stage_support(REF_OOF[ds])
        ax.axhline(full, color=INK, ls="--", lw=.8)
        ax.axhline(majority * 100, color=INK, ls=":", lw=.8)
        if k == 0:
            ax.legend(handles=[Line2D([], [], color=INK, ls="--", label="all eight bands"),
                               Line2D([], [], color=INK, ls=":", label="majority class")],
                      loc="upper right", fontsize=6.8, frameon=False, borderaxespad=.2, labelspacing=.25)
        ax.set_xticks(range(8)), ax.set_xticklabels(BAND_LABELS, fontsize=7.0, rotation=90)
        ax.tick_params(axis="x", length=0, pad=1)
        ax.set_ylim(0, 100), ax.set_xlim(-.7, 7.7)
        if k == 0:
            ax.set_ylabel("Single-band accuracy (%)")
        label(ax, "ghi"[k])
    cb = fig.colorbar(im, ax=heat, fraction=.03, pad=.03, ticks=[-20, -5, -1, 0, 1, 5, 20])
    cb.ax.set_yticklabels(["−20", "−5", "−1", "0", "1", "5", "20"])
    cb.ax.minorticks_off()
    cb.set_label("Δ F1, full − LOBO (pp)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    save(fig, "fig4_bands")


def channels_figure():
    """Fig. 5: derivations. (a) ISRUC accuracy by derivation subset; (b) Sleep-EDF / DREAMS accuracy change
    when one derivation is removed; (c-e) N1 and REM F1 of each configuration. Sources: attribution_per_subject/."""
    stats = pd.read_csv(ATTR / "fold_stats_ddof1.csv").set_index(["dataset", "analysis", "config"])

    def wide(key, col):  # subject x config table of one analysis run
        return pd.read_csv(ATTR / f"{key[0]}_{key[1]}_per_subject.csv").pivot(index="subject", columns="config", values=col)

    def mean(key, cfg, col="accuracy_mean"):  # fold mean (percent); key = (dataset, analysis)
        return stats.loc[(key[0], key[1], cfg), col]

    K6, K2 = ("isruc", "channel6ch"), ("isruc", "channel2ch")
    EDF, DRM = ("sleep_edf", "channel2ch"), ("dreams", "channel2ch")
    oof = {"sleep_edf": RESULTS / "common/channel_analysis_oof/sleep_edf/2ch/20261218_fast/oof/all_channels.npz",
           "isruc": REF_OOF["isruc"], "dreams": RESULTS / "common/channel_analysis_oof/dreams/2ch/20261219_022329/oof/all_channels.npz"}

    fig = plt.figure(figsize=(WIDTH, 5.9))
    gs0 = fig.add_gridspec(2, 1, height_ratios=[1, 1.08], hspace=.42, left=.07, right=.99, top=.94, bottom=.17)
    top = gs0[0].subgridspec(1, 2, width_ratios=[1.6, 1], wspace=.3)
    bot = gs0[1].subgridspec(1, 3, width_ratios=[1.25, 2.5, 1.25], wspace=.22)

    # (a) ISRUC: six derivations, frontal pair, each single derivation
    ax = fig.add_subplot(top[0])
    isruc = [("6 deriv.", K6, "all_channels"), ("F3+F4", K2, "all_channels")] + \
            [(c, K6, f"only_{i}") for i, c in enumerate(ISRUC_CHANNELS)]
    bars_with_dots(ax, np.arange(8), [mean(k, c) for _, k, c in isruc],
                   [wide(k, "accuracy")[c].dropna().to_numpy() * 100 for _, k, c in isruc], TEAL)
    ax.patches[0].set_color(SLATE)  # the reference and the frontal pair differ from the single derivations
    ax.patches[1].set_color(GREY1)
    ax.set_xticks(range(8)), ax.set_xticklabels([n for n, _, _ in isruc], fontsize=7)
    ax.set_ylim(20, 100), ax.set_xlim(-.7, 7.7)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("ISRUC-Sleep ($n=39$)")
    label(ax, "a")

    # (b) Sleep-EDF / DREAMS: cost of removing one of the two derivations
    ax = fig.add_subplot(top[1])
    pairs = [(EDF, "no_0", "− Fpz-Cz", BLUE), (EDF, "no_1", "− Pz-Oz", BLUE),
             (DRM, "no_0", "− FP1-A2", GOLD), (DRM, "no_1", "− CZ-A1", GOLD)]
    subject_delta = [(wide(k, "accuracy")["all_channels"] - wide(k, "accuracy")[c]).dropna().to_numpy() * 100
                     for k, c, _, _ in pairs]
    bars_with_dots(ax, np.arange(4), [mean(k, "all_channels") - mean(k, c) for k, c, _, _ in pairs], subject_delta, BLUE)
    for i, (_, _, _, colour) in enumerate(pairs):
        ax.patches[i].set_color(colour)
    ax.axhline(0, color=INK, lw=.6, zorder=1)
    ax.axvline(1.5, color=GREY2, lw=.6, zorder=1)
    ax.set_xticks(range(4)), ax.set_xticklabels([n for _, _, n, _ in pairs], fontsize=7)
    low = -30
    ax.set_ylim(low, 45), ax.set_xlim(-.7, 3.7)
    for xi, vals in zip(np.arange(4), subject_delta):  # subjects below the axis limit: triangle labelled with the value
        out = vals[vals < low]
        if len(out):
            ax.scatter([xi], [low + 1.5], marker="v", s=22, facecolor="white", edgecolor=INK, lw=.6, zorder=4)
            ax.text(xi, low + 4.5, "\n".join(f"−{abs(v):.0f}" for v in out), ha="center", va="bottom", fontsize=6)
    ax.set_ylabel("Δ accuracy, all − one removed (pp)")
    label(ax, "b")
    ax.legend(handles=[patches.Patch(color=BLUE, label="Sleep-EDF"), patches.Patch(color=GOLD, label="DREAMS")],
              loc="upper left", fontsize=6.5)

    # (c-e) N1 and REM F1 per configuration (dots: subjects with >= 1 epoch of the stage)
    panels = [(EDF, "Sleep-EDF ($n=72$)", [("both", EDF, "all_channels"), ("Fpz-Cz", EDF, "only_0"), ("Pz-Oz", EDF, "only_1")]),
              (K6, "ISRUC-Sleep ($n=39$)", isruc),
              (DRM, "DREAMS ($n=27$)", [("both", DRM, "all_channels"), ("FP1-A2", DRM, "only_0"), ("CZ-A1", DRM, "only_1")])]
    for k, (ref, title, cfgs) in enumerate(panels):
        ax = fig.add_subplot(bot[k])
        support, _ = stage_support(oof[ref[0]])
        x = np.arange(len(cfgs))
        for j, (off, stage, colour) in enumerate(((-.19, "N1", TEAL), (.19, "REM", GOLD))):
            ax.bar(x + off, [mean(key, c, f"F1_{stage}") for _, key, c in cfgs], width=.38,
                   color=colour, edgecolor=INK, linewidth=.5, zorder=2)
            for xi, (_, key, c) in zip(x, cfgs):
                col = wide(key, f"F1_{stage}")[c].dropna()
                vals = [v * 100 for u, v in col.items() if (1 if stage == "N1" else 4) in support[str(u)]]
                ax.scatter(xi + off + jitter(len(vals), k * 7 + j, .1), vals, s=5, color=INK, alpha=.35, lw=0, zorder=3)
        ax.set_xticks(x), ax.set_xticklabels([n for n, _, _ in cfgs], fontsize=6.6 if k == 1 else 7)
        ax.set_ylim(0, 100), ax.set_xlim(-.6, len(cfgs) - .4)
        if k == 0:
            ax.set_ylabel("Per-stage F1 (%)")
            ax.legend(handles=[patches.Patch(color=TEAL, label="N1"), patches.Patch(color=GOLD, label="REM")],
                      loc="upper right", fontsize=6.5)
        ax.set_title(title)
        label(ax, "cde"[k])
    save(fig, "fig5_channels")


def transfer_figure():
    """Fig. 6: zero-shot Sleep-EDF -> ISRUC transfer at the subject level. Bars = pooled values (Table 7);
    dots = the 18 target subjects; pale vertical range with a diamond (mean) = in-domain subject-wise CV
    accuracy of the same subjects (results/isruc/sleep_evaluation_subjects_isruc_20261201_022312.csv)."""
    run = RESULTS / "common/brb_recheck/cross_dataset_20261218_095451"
    pooled = pd.read_csv(run / "cross_dataset_results.csv").set_index("Algorithm")
    ind = pd.read_csv(RESULTS / "isruc/sleep_evaluation_subjects_isruc_20261201_022312.csv")
    ind["subject"] = ind.subject.astype(str)
    algos = [("HandcraftedFeatures+RF", GOLD), ("DeepSleepNet", LBLUE), ("SCA-FBTS", TEAL)]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    fig.subplots_adjust(left=.07, right=.99, top=.8, bottom=.27, wspace=.25)
    for i, (a, colour) in enumerate(algos):
        z = np.load(run / f"cross_dataset_predictions_{a.replace('+', '_')}.npz", allow_pickle=True)
        y, p, s = z["y_true"], z["y_pred"], z["subject"].astype(str)
        subs = np.unique(s)
        np.testing.assert_allclose((p == y).mean(), pooled.loc[a, "Accuracy"], atol=1e-6)  # Table 7
        acc = np.array([(p[s == u] == y[s == u]).mean() for u in subs]) * 100
        share = np.array([(p[s == u] == 0).mean() for u in subs]) * 100
        axes[0].bar(i, pooled.loc[a, "Accuracy"] * 100, width=.62, color=colour, edgecolor=INK, lw=.5, zorder=2)
        axes[0].scatter(i + jitter(len(subs), i, .2), acc, s=9, color=INK, alpha=.4, lw=0, zorder=3)
        same = ind[(ind.algorithm == a) & ind.subject.isin(subs)].drop_duplicates("subject").accuracy * 100
        assert len(same) == len(subs), (a, len(same))
        axes[0].plot([i + .45, i + .45], [same.min(), same.max()], color=colour, lw=4, alpha=.3, solid_capstyle="butt", zorder=1)
        axes[0].scatter([i + .45], [same.mean()], marker="D", s=16, color=colour, edgecolor=INK, lw=.4, zorder=4)
        axes[1].bar(i, (p == 0).mean() * 100, width=.62, color=colour, edgecolor=INK, lw=.5, zorder=2)
        axes[1].scatter(i + jitter(len(subs), i + 7, .2), share, s=9, color=INK, alpha=.4, lw=0, zorder=3)
    majority = (y == 0).mean() * 100
    np.testing.assert_allclose(majority, pooled.loc["SCA-FBTS", "Majority-Baseline"] * 100, atol=.05)
    axes[0].axhline(majority, color=INK, ls=":", lw=.8)
    axes[1].axhline(majority, color=INK, ls=":", lw=.8)
    names = [DISPLAY[a].replace("Handcrafted features + RF", "Handcrafted\nfeatures + RF")
             .replace("DeepSleepNet-inspired CNN", "DeepSleepNet-\ninspired CNN") for a, _ in algos]
    for ax, ylab, tag in zip(axes, ["Accuracy on ISRUC (%)", "Predictions labelled W (%)"], "ab"):
        ax.set_xticks(range(3)), ax.set_xticklabels(names, fontsize=6.8)
        ax.set_xlim(-.6, 2.6), ax.set_ylim(0, 100)
        ax.yaxis.set_major_locator(MultipleLocator(20))
        ax.set_ylabel(ylab)
        label(ax, tag)
    handles = [patches.Patch(facecolor=GREY1, edgecolor=INK, label="pooled zero-shot value"),
               Line2D([], [], marker="o", ls="", color=INK, alpha=.5, ms=3, label="individual target subjects ($n=18$)"),
               Line2D([], [], marker="D", ls="", color=GREY1, markeredgecolor=INK, ms=4, label="in-domain subject-wise CV, same subjects (range; mean)"),
               Line2D([], [], color=INK, ls=":", lw=.8, label=f"majority class (W; {majority:.1f}% of epochs)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.0), fontsize=7)
    save(fig, "fig6_transfer")


FIGURES = {"fig1": ("fig1_workflow", workflow), "fig2": ("fig2_stage_f1", stage_f1_figure),
           "fig3": ("fig3_confusion", confusion), "fig4": ("fig4_bands", bands_figure),
           "fig5": ("fig5_channels", channels_figure), "fig6": ("fig6_transfer", transfer_figure),
           "fig7": ("fig7_noise", noise), "fig8": ("fig8_efficiency", efficiency),
           "fig9": ("fig9_hypnogram", hypnogram)}


def main(only=None):
    if only:
        # Keep the original numeric keys working. Named targets follow the manuscript.
        aliases = {"workflow": "fig1", "hypnogram": "fig9"}
        only = {aliases.get(k, k) for k in only}
        unknown = only.difference(FIGURES)
        if unknown:
            raise ValueError(f"Unknown figure key(s): {sorted(unknown)}")
    failed = []
    for key, (stem, fun) in FIGURES.items():
        if only and key not in only:
            continue
        try:
            fun()
        except Exception as e:  # report, do not substitute data
            failed.append((stem, e))
            print(f"!! {stem}: {type(e).__name__}: {e}")
    if failed:
        print("\nNOT BUILT: " + "; ".join(f"{s} ({e})" for s, e in failed))
    return failed


if __name__ == "__main__":
    sys.exit(int(bool(main(sys.argv[1:] or None))))
