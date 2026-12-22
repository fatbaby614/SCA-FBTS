"""Build the vector figures (PDF, 190 mm wide) for the Brain Research Bulletin manuscript.

Every plotted value is read from the result files named in each function; nothing is
typed in by hand except the cohort descriptions of the workflow schematic.
Run:  python code/build_brb_figures.py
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
    """Save a 190 mm wide PDF, check its size and write a PNG preview (110 dpi) elsewhere."""
    assert abs(fig.get_figwidth() - WIDTH) < 1e-6, fig.get_figwidth()
    FIG.mkdir(parents=True, exist_ok=True)
    pdf = FIG / f"{stem}.pdf"
    fig.savefig(pdf, facecolor="white", metadata={"Title": stem.replace("_", " "), "Creator": "Matplotlib"})
    PREVIEW.mkdir(parents=True, exist_ok=True)
    png = PREVIEW / f"{stem}.png"  # preview only: kept out of the figures directory
    fig.savefig(png, dpi=110, facecolor="white")
    plt.close(fig)
    size = pdf.stat().st_size
    assert size > 10_000, f"{pdf.name} is only {size} bytes"
    print(f"{pdf}  {size/1024:.1f} KB  (preview {png})")
    return pdf


def fmt_pct(p):
    return "<0.1" if 0 < p < .05 else f"{p:.1f}"




# ----------------------------------------------------------------------------- Fig. 1
def workflow():
    """Research-design schematic (icon-driven, no data): (a) pipeline, (b) evaluation axes.

    2026-12-21 作者要求“图案为主”：卡片只留标题 + 一行小字，技术细节全部交给图注。
    """
    fig, a = plt.subplots(figsize=(WIDTH, 3.8))
    fig.subplots_adjust(left=.005, right=.995, top=.995, bottom=.005)
    a.set(xlim=(0, 1), ylim=(0, 1))
    a.axis("off")
    edge, fill = "#91aaa8", "#f1f6f5"
    AR = fig.get_figheight() / fig.get_figwidth()  # data-x unit per data-y unit (视觉等比例用)
    a.text(.004, .995, "(a) Pipeline", va="top", fontsize=9, fontweight="bold")
    a.text(.004, .435, "(b) Evaluation axes", va="top", fontsize=9, fontweight="bold")

    def squiggle(x, y, w, h, cycles=4, lw=1.2, colour=TEAL, jitter=0, seed=0):
        t = np.linspace(0, 1, 400)
        sig = np.sin(2 * np.pi * cycles * t) + .45 * np.sin(2 * np.pi * (cycles * 2.7) * t + 1.3)
        if jitter:
            sig = sig + jitter * np.random.default_rng(seed).normal(0, 1, t.size)
        a.plot(x + t * w, y + h / 2 + h * .42 * sig / 1.6, color=colour, lw=lw,
               solid_capstyle="round")

    def card(x, y, w, h, title, sub=None, icon=None, title_pt=8, sub_pt=6.4):
        a.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.004,rounding_size=.012",
                                           edgecolor=edge, facecolor=fill, lw=.8))
        if icon is not None:
            icon(x + .012, y + h * .50, w - .024, h * .42)
        a.text(x + w / 2, y + h * .35, title, ha="center", va="center", fontsize=title_pt, fontweight="bold")
        if sub:
            a.text(x + w / 2, y + h * .15, sub, ha="center", va="center", fontsize=sub_pt,
                   color="#5a6670", linespacing=1.35)

    # ---- pipeline icons -----------------------------------------------------
    def grid_icon(x, y, w, h):
        for k in range(1, 4):
            a.plot([x, x + w], [y + h * k / 4] * 2, color=GREY2, lw=.6)
        for k in range(1, 6):
            a.plot([x + w * k / 6] * 2, [y, y + h], color=GREY2, lw=.6)
        squiggle(x, y, w, h, cycles=3.5, lw=1.3)

    def bank(x, y, w, h):
        cmap = LinearSegmentedColormap.from_list("band", [LBLUE, TEAL])
        t = np.linspace(0, 1, 240)
        for k in range(8):
            yy = y + h * (k + .5) / 8
            a.plot(x + t * w, yy + (h / 8) * .38 * np.sin(2 * np.pi * (1.5 + 1.5 * k) * t),
                   color=cmap(k / 7), lw=1.0, solid_capstyle="round")

    def cov(x, y, w, h):
        M = [[.95 if i == j else max(.08, .6 - .1 * abs(i - j)) for j in range(6)] for i in range(6)]
        s = min(w / AR, h) / 6  # cell side, data-y units
        ox, oy = x + (w - 6 * s * AR) / 2, y + (h - 6 * s) / 2
        for i in range(6):
            for j in range(6):
                a.add_patch(patches.Rectangle((ox + j * s * AR, oy + (5 - i) * s),
                                              s * AR * .9, s * .9, facecolor=TEAL,
                                              alpha=M[i][j], edgecolor="none"))

    def tangent(x, y, w, h):
        # Riemannian picture: sphere (manifold) + plane tangent at P + tangent vectors
        r = min(h * .40, w / (2.4 * AR))          # radius, data-y units
        cx, cy = x + w * .34, y + h * .42
        a.add_patch(patches.Ellipse((cx, cy), 2 * r * AR, 2 * r, fill=False, edgecolor=INK, lw=.9))
        ang = np.deg2rad(72)                       # contact near the top: plane reads almost flat
        rad = (AR * np.cos(ang), np.sin(ang))     # radius direction, data coords
        tan = (-AR * np.sin(ang), np.cos(ang))    # display-perpendicular direction
        P = (cx + r * rad[0], cy + r * rad[1])    # contact point
        L, D = h * .34, h * .27                   # plane half-length / depth
        depth = (AR * .8, -.5)
        corners = [(P[0] + s1 * L * tan[0] + s2 * D * depth[0],
                    P[1] + s1 * L * tan[1] + s2 * D * depth[1])
                   for s1, s2 in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        a.plot([cx, P[0]], [cy, P[1]], color=GREY1, lw=.7, ls=(0, (2, 2)))  # radius to P
        a.add_patch(patches.Polygon(corners, closed=True, facecolor=TEAL, alpha=.30,
                                    edgecolor=TEAL, lw=1.0))
        a.plot([P[0]], [P[1]], marker="o", ms=3.2, ls="", color=INK)
        for s in (1, -1):                          # two tangent vectors in the plane
            a.annotate("", xy=(P[0] + s * L * .7 * tan[0], P[1] + s * L * .7 * tan[1]),
                       xytext=P, arrowprops=dict(arrowstyle="->", color=INK, lw=.9))

    def svm(x, y, w, h):
        rng = np.random.default_rng(0)
        for cx0, cy0, col in ((.30, .66, TEAL), (.70, .34, GOLD)):
            a.plot(x + (cx0 + rng.normal(0, .10, 12)) * w,
                   y + (cy0 + rng.normal(0, .13, 12)) * h,
                   marker="o", ms=2.6, ls="", color=col, alpha=.85)
        a.plot([x + .46 * w, x + .56 * w], [y + .95 * h, y + .05 * h],
               color=INK, lw=.9, ls=(0, (3, 2)))

    # ---- evaluation-axis icons ---------------------------------------------
    def algo_icon(x, y, w, h):
        # left: decision tree (classical baselines) | right: neural network (deep baselines)
        root = (x + w * .20, y + h * .84)
        kids = [(x + w * .09, y + h * .52), (x + w * .31, y + h * .52)]
        leaves = [(x + w * .03, y + h * .18), (x + w * .15, y + h * .18),
                  (x + w * .25, y + h * .18), (x + w * .37, y + h * .18)]
        for k in kids:
            a.plot([root[0], k[0]], [root[1], k[1]], color=GREY1, lw=.7)
        for k, pair in zip(kids, (leaves[:2], leaves[2:])):
            for lf in pair:
                a.plot([k[0], lf[0]], [k[1], lf[1]], color=GREY1, lw=.7)
        a.plot([root[0]], [root[1]], marker="o", ms=3.6, ls="", color=TEAL)
        for p in kids + leaves:
            a.plot([p[0]], [p[1]], marker="o", ms=3, ls="", color=INK)
        a.plot([x + w * .46, x + w * .46], [y + h * .10, y + h * .90], color=GREY2, lw=.6)
        L0 = [(x + w * .56, y + h * f) for f in (.16, .50, .84)]
        L1 = [(x + w * .76, y + h * f) for f in (.16, .50, .84)]
        L2 = [(x + w * .95, y + h * f) for f in (.33, .67)]
        for A, B in ((L0, L1), (L1, L2)):
            for p in A:
                for q in B:
                    a.plot([p[0], q[0]], [p[1], q[1]], color=GREY1, lw=.5)
        for i, layer in enumerate((L0, L1, L2)):
            for p in layer:
                a.plot([p[0]], [p[1]], marker="o", ms=3, ls="",
                       color=TEAL if i == 1 else INK)

    def ablation_icon(x, y, w, h):
        # pipeline strip with one component pulled out (one arm removed per step)
        bw, bh = w * .66, h * .30
        bx, by = x + w * .05, y + h * .16
        a.add_patch(patches.FancyBboxPatch((bx, by), bw, bh,
                                           boxstyle="round,pad=.002,rounding_size=.008",
                                           facecolor=TEAL, alpha=.35, edgecolor=edge, lw=.7))
        for k in range(1, 4):
            a.plot([bx + bw * k / 4] * 2, [by, by + bh], color=edge, lw=.7)
        cell_w = bw / 4
        # the second cell is missing (erased) and sits dashed above, with an arrow
        a.add_patch(patches.Rectangle((bx + bw * .25, by), cell_w, bh, facecolor=fill,
                                      edgecolor=INK, lw=.7, ls=(0, (2, 2))))
        gx, gy = bx + bw * .44, y + h * .62
        a.add_patch(patches.Rectangle((gx, gy), cell_w, bh, facecolor=TEAL, alpha=.35,
                                      edgecolor=INK, lw=.7, ls=(0, (2, 2))))
        a.annotate("", (gx + cell_w * .5, gy - .004),
                   (bx + bw * .375, by + bh + .006),
                   arrowprops=dict(arrowstyle="->", color=INK, lw=.8))

    def bandlobo_icon(x, y, w, h):  # eight bands, one left out
        bw = w / 12.0
        for k in range(8):
            bh = h * (.30 + .07 * ((k * 5) % 7))
            hollow = k == 3
            a.add_patch(patches.Rectangle((x + w * .06 + k * bw * 1.5, y + h * .10),
                                          bw, bh, facecolor="none" if hollow else TEAL,
                                          edgecolor=INK if hollow else edge, lw=.7,
                                          ls=(0, (2, 2)) if hollow else "-"))

    def head_icon(x, y, w, h):  # electrode montage on a head
        r = min(h * .42, w / (2.2 * AR))
        cx, cy = x + w * .5, y + h * .5
        a.add_patch(patches.Ellipse((cx, cy), 2 * r * AR, 2 * r, fill=False, edgecolor=INK, lw=.9))
        for ang in (25, 75, 130, 210, 250, 330):
            rad = np.deg2rad(ang)
            a.plot([cx + r * AR * .68 * np.cos(rad)], [cy + r * .68 * np.sin(rad)],
                   marker="o", ms=3.4 if ang == 75 else 2.6, ls="",
                   color=TEAL if ang == 75 else GREY1)

    def stress_icon(x, y, w, h):  # noisy -> clean (zero-shot transfer)
        squiggle(x, y + h * .1, w * .34, h * .8, cycles=4, lw=1.0, colour=GREY1,
                 jitter=.9, seed=1)
        a.annotate("", (x + w * .58, y + h * .5), (x + w * .40, y + h * .5),
                   arrowprops=dict(arrowstyle="->", color=INK, lw=.9))
        squiggle(x + w * .64, y + h * .1, w * .34, h * .8, cycles=4, lw=1.3, colour=TEAL)

    # ---- (a) three database chips, each with its own channel traces ---------
    cw, ch, gap = .145, .133, .02
    chips = [  # (name, [(cycles, lw, jitter, seed), ...])  2 slow / 3 dense / 2 mixed
        ("Sleep-EDF", [(2.5, 1.1, 0, 0), (3.5, .9, 0, 0)]),
        ("ISRUC-Sleep", [(6, .9, 0, 0), (8, .8, 0, 0), (10, .7, 0, 0)]),
        ("DREAMS", [(4, 1.0, 0, 0), (6, .8, .4, 2)])]
    for k, (name, specs) in enumerate(chips):
        x, y = .006, .50 + (2 - k) * (ch + gap)
        a.add_patch(patches.FancyBboxPatch((x, y), cw, ch, boxstyle="round,pad=.004,rounding_size=.012",
                                           edgecolor=edge, facecolor=fill, lw=.8))
        a.text(x + cw / 2, y + ch * .70, name, ha="center", va="center",
               fontsize=7.4, fontweight="bold")
        top, bot = y + ch * .46, y + ch * .12
        n = len(specs)
        step = (top - bot) / max(n - 1, 1)
        for j, (cyc, lw_, jit, sd) in enumerate(specs):
            ty = bot + step * j if n > 1 else (top + bot) / 2
            th = (step * .6 if n > 1 else (top - bot) * .6)
            squiggle(x + cw * .14, ty - th / 2, cw * .72, th, cycles=cyc, lw=lw_,
                     jitter=jit, seed=sd)

    # ---- (a) left-to-right processing chain ---------------------------------
    stages = [("Common grid", "0.5–30 Hz, 100 Hz\n30-s epochs", grid_icon),
              ("Filter bank", "8 bands\n(delta … high beta)", bank),
              ("Covariance", "Per-band OAS\n(SPD)", cov),
              ("Tangent space", "Fréchet mean;\nANOVA selection", tangent),
              ("Classifier", "class-weighted\nRBF-SVM · smoothing", svm)]
    x_start, w, g = .175, .148, .017
    yb, hb = .50, .44
    for i, (title, sub, icon) in enumerate(stages):
        x = x_start + i * (w + g)
        card(x, yb, w, hb, title, sub, icon)
        if i < len(stages) - 1:
            a.annotate("", (x + w + g - .004, yb + hb / 2), (x + w + .004, yb + hb / 2),
                       arrowprops=dict(arrowstyle="->", color=INK, lw=.85))
    a.annotate("", (x_start - .004, yb + hb / 2), (.006 + cw + .004, yb + hb / 2),
               arrowprops=dict(arrowstyle="->", color=INK, lw=.85))
    x4 = x_start + 3 * (w + g)
    a.text(x4 + w + g / 2, yb - .03, "Fitted on training folds only", ha="center", va="center",
           fontsize=6.8, color="#5a6670", style="italic")

    # ---- (b) five evaluation axes ------------------------------------------
    # 2026-12-22 来源：第四轮复核——图内文字 "one component per step" 与图注不一致（B→D 同时差在表示与
    # 标准化），改为 "Prespecified contrasts across arms A–G"。
    axes_ = [("Algorithms", "6 baselines · subject-wise\n5-fold CV · Wilcoxon", algo_icon),
             ("Ablation", "Prespecified contrasts\nacross arms A–G", ablation_icon),
             ("Frequency bands", "Leave-one-band-out ·\nsingle-band runs", bandlobo_icon),
             ("Channels", "Leave-one-out ·\n6 / 2 / 1 channels", head_icon),
             ("Stress tests", "Noise 20/10/5 dB ·\nzero-shot transfer", stress_icon)]
    ew, eg = .188, .0125
    for i, (title, sub, icon) in enumerate(axes_):
        card(.006 + i * (ew + eg), .07, ew, .33, title, sub, icon)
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
    print("\nFig. 8 efficiency (Sleep-EDF): name, acc %, size MB, train s/fold")
    for i, row in df.iterrows():
        print(f"  {row['name']:26s} {acc[i]:6.2f} ± {sd[i]:.2f}  {size[i]:10.5f}  {ttime[i]:9.1f}")
    for k, (xs, xlabel, ss) in enumerate([(size, "Serialised model size (MB)", np.full(7, 30)),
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



# ----------------------------------------------------------------------------- Fig. 9
def example_record():
    """Median-macro-F1 Sleep-EDF recording (SCA-FBTS, seed 42) with the matching OOF predictions."""
    scores = pd.read_csv(FAIR / "per_subject_metrics.csv")
    scores = scores[(scores.algo == "SCA-FBTS-full") & (scores.seed == 42)]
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
        raise FileNotFoundError("Fig. 9: missing inputs: " + "; ".join(missing))
    timeline = json.loads(tl_path.read_text(encoding="utf-8"))
    starts, labels = [], []
    for t0, n, lab in timeline["runs"]:
        starts.extend(range(t0, t0 + 30 * n, 30))
        labels.extend([lab] * n)
    starts, labels = np.array(starts), np.array(labels)
    with np.load(sca_path, allow_pickle=True) as z:
        ids = z["record_id"].astype(str)
        idx = ids == record
        y, p_sca = z["y_true"][idx], z["y_pred"][idx]
        assert set(z["subject"][idx].astype(str)) == {str(case.subject)} and int(z["seed"]) == 42
    with np.load(tiny_path, allow_pickle=True) as z:
        idx_t = z["record_id"].astype(str) == record
        assert np.array_equal(z["y_true"][idx_t], y) and idx_t.sum() == idx.sum() and int(z["seed"]) == 42
        p_tiny = z["y_pred"][idx_t]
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
    ex = example_record()
    t, y, order = ex["starts"], ex["y"], np.array([4, 2, 1, 0, 3])
    local = ex["window"]
    traces = [("Reference", y, INK), ("SCA-FBTS", ex["sca"], TEAL),
              ("TinySleepNet-inspired\nCNN", ex["tiny"], BLUE)]
    fig = plt.figure(figsize=(WIDTH, 6.5))
    gs = fig.add_gridspec(8, 1, height_ratios=[1, 1, 1, .38, 1, 1, 1, .55],
                          left=.195, right=.98, top=.945, bottom=.085, hspace=.24)
    full = [fig.add_subplot(gs[j]) for j in (0, 1, 2)]
    zoom = [fig.add_subplot(gs[j]) for j in (4, 5, 6)]
    err = fig.add_subplot(gs[7])
    for k, (who, values, color) in enumerate(traces):
        for j, a in enumerate((full[k], zoom[k])):
            a.set_ylim(-.28, 4.28)
            a.set_yticks(range(5), ["N3", "N2", "N1", "REM", "W"])
            a.tick_params(axis="y", labelsize=7, pad=2, length=0)
            a.text(-.035, .5, who, transform=a.transAxes, ha="right", va="center", fontsize=7.5,
                   color=color, linespacing=1.15)
            a.grid(axis="y", lw=.35, color="#d6dfe2")
            a.spines["left"].set_visible(False)
            a.tick_params(axis="x", length=0, labelbottom=False)
            if j == 0:
                for ix in np.split(np.arange(len(t)), ex["gaps"] + 1):
                    a.step(np.r_[t[ix], t[ix[-1]] + 30] / 3600, order[np.r_[values[ix], values[ix][-1]]],
                           where="post", color=color, lw=.7)
                a.axvspan((ex["onset"] - 300) / 3600, (ex["onset"] + 300) / 3600, color="#e6eaec", lw=0, zorder=0)
                for i in ex["gaps"]:
                    a.axvline((t[i] + 30) / 3600, color="#737f88", lw=.7, ls=":")
                a.set_xlim(t[0] / 3600, (t[-1] + 30) / 3600)
                a.xaxis.set_major_locator(MultipleLocator(3))
            else:
                x = (t[local] - ex["onset"]) / 60
                a.step(np.r_[x, 5], order[np.r_[values[local], values[local][-1]]], where="post", color=color, lw=1.4)
                a.axvline(0, color="#737f88", lw=.65, ls=":")
                a.set_xlim(-5, 5)
    full[2].tick_params(axis="x", length=2, labelbottom=True, labelsize=7.5, pad=2)
    full[2].set_xlabel("Hours since the start of the PSG recording", fontsize=8, labelpad=1)
    full[0].set_title(f"(a) Scored interval of the held-out recording {ex['record']} "
                      f"(subject {ex['subject']}, {len(y)} epochs)", loc="left", pad=9)
    for i in ex["gaps"]:
        full[0].text((t[i] + 30) / 3600, 4.45, "1-min gap", ha="center", fontsize=7, color="#737f88")
    zoom[0].set_title("(b) ±5 min around the first reference W–N1–N2 sequence", loc="left", pad=7)
    x = (t[local] - ex["onset"] + 15) / 60
    missed = (y[local] == 1) & (ex["sca"][local] != 1)
    extra = (y[local] != 1) & (ex["sca"][local] == 1)
    err.scatter(x[missed], np.zeros(missed.sum()), marker="v", s=24, color=TEAL, label="Missed N1 (SCA-FBTS)")
    err.scatter(x[extra], np.zeros(extra.sum()), marker="x", s=28, linewidth=1.3, color=GOLD, label="False N1 (SCA-FBTS)")
    err.set(xlim=(-5, 5), ylim=(-1, 1), yticks=[], xticks=range(-5, 6))
    err.spines["left"].set_visible(False)
    err.tick_params(axis="x", length=2, pad=1, labelsize=7.5)
    err.set_xlabel("Minutes from the first reference N1 epoch in this sequence", fontsize=8, labelpad=2)
    err.legend(loc="upper right", bbox_to_anchor=(1, -.75), ncol=2, fontsize=7.5, handletextpad=.3, columnspacing=1.5)
    print(f"\nFig. 9 hypnogram: record {ex['record']} ({ex['subject']}), {len(y)} epochs, "
          f"held-out accuracy SCA-FBTS {ex['acc_sca']:.4f}, TinySleepNet {ex['acc_tiny']:.4f}; "
          f"zoom {ex['onset']-300}-{ex['onset']+300} s: reference N1 {int((y[local]==1).sum())}, "
          f"missed {int(missed.sum())}, false {int(extra.sum())}")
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
    fig = plt.figure(figsize=(WIDTH, 7.3))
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
        ax.set_xticks(range(8)), ax.set_xticklabels(BAND_LABELS, fontsize=6.3, rotation=90)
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
                        fontsize=5.4, color="white" if t > .75 or t < .25 else INK)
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
                      loc="upper right", fontsize=6.5)
        ax.set_xticks(range(8)), ax.set_xticklabels(BAND_LABELS, fontsize=6.3, rotation=90)
        ax.tick_params(axis="x", length=0, pad=1)
        ax.set_ylim(15, 95), ax.set_xlim(-.7, 7.7)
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
    main(sys.argv[1:] or None)
