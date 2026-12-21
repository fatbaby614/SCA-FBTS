"""Draw the two SBR figures from recording- and participant-level results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BLUE, RUST, INK, GRAY = "#185D76", "#9A462A", "#22282D", "#70787D"
ORDER = ["sleep_edf", "isruc", "dreams"]
NAMES = ["Sleep-EDF", "ISRUC", "DREAMS"]
WIDTH = 174 / 25.4


def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                         "ytick.labelsize": 9, "axes.linewidth": .65, "axes.edgecolor": GRAY,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"})


def panel(ax, label):
    ax.text(-.02, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=10)


def save(fig, base, number):
    for extension in ("pdf", "eps", "png"):
        fig.savefig(base / f"Fig{number}.{extension}", dpi=600)
    plt.close(fig)


def recording_figure(nights):
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.83),
                                     gridspec_kw={"width_ratios": [1.72, 1]})
    fig.subplots_adjust(left=.115, right=.98, top=.80, bottom=.24, wspace=.25)
    rng = np.random.default_rng(54)
    for index, ds in enumerate(ORDER):
        y = 2 - index
        sub = nights[nights.dataset == ds]
        left.scatter(sub.error_min, y + rng.uniform(-.24, .24, len(sub)), s=10,
                     facecolor="#99BACA", edgecolor=BLUE, linewidth=.35, zorder=2)
        left.plot(sub.error_min.mean(), y, marker="D", markersize=6,
                  markeredgecolor="white", markeredgewidth=.7, color=INK, zorder=3)
        x1, x2 = sub[["wake_as_sleep_min", "sleep_as_wake_min"]].mean()
        right.plot([x1, x2], [y+.11, y-.11], color="#B6BDC0", lw=1)
        right.plot(x1, y+.11, "o", ms=5.5, color=BLUE)
        right.plot(x2, y-.11, "s", ms=5.3, markerfacecolor="white", markeredgecolor=RUST, mew=1.2)
    for ax in (left, right):
        ax.set_ylim(-.53, 2.53)
        ax.set_yticks([2, 1, 0])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DBE0E2", linewidth=.5)
    left.axvline(0, ls=(0, (3, 3)), color=GRAY, lw=.8, zorder=1)
    left.set(yticklabels=NAMES, xlabel="Automated minus reference sleep (min)",
             xlim=(-410, 220), xticks=[-400, -300, -200, -100, 0, 100, 200])
    right.set(yticklabels=[], xlabel="Mean misclassified time (min)", xlim=(0, 61), xticks=[0, 20, 40, 60])
    keys = [Line2D([], [], marker="o", ls="", color=BLUE, ms=5),
            Line2D([], [], marker="s", ls="", mfc="white", mec=RUST, mew=1.2, ms=5)]
    right.legend(keys, ["Wake scored as sleep", "Sleep scored as wake"], loc="upper left",
                 bbox_to_anchor=(-.01, 1.27), borderaxespad=0, fontsize=8, frameon=False,
                 handletextpad=.35, labelspacing=.15)
    left.legend([Line2D([], [], marker="D", color=INK, ls="", ms=5)], ["Mean signed error"],
                loc="upper right", bbox_to_anchor=(1.04, 1.21), frameon=False, fontsize=8)
    panel(left, "a")
    panel(right, "b")
    return fig


def change_figure(pairs, estimates):
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 3.17),
                                     gridspec_kw={"width_ratios": [1.07, 1]})
    fig.subplots_adjust(left=.102, right=.985, bottom=.22, top=.84, wspace=.38)
    six = pairs[(pairs.hours == 6) & (pairs.interval == "shared") & (pairs.coverage >= .95)]
    x, y = six.reference_change_min, six.predicted_change_min
    opposite = x * y < 0
    left.plot([-160, 205], [-160, 205], color=GRAY, linewidth=.85)
    for zero in (left.axhline, left.axvline):
        zero(0, color="#9FA8AC", linestyle="--", lw=.7)
    left.scatter(x[~opposite], y[~opposite], color=BLUE, s=15, edgecolor="white", lw=.35, zorder=3)
    left.scatter(x[opposite], y[opposite], color=RUST, s=24, marker="x", lw=1.2, zorder=3)
    left.set(xlim=(-160, 205), ylim=(-160, 205), xticks=[-150, -75, 0, 75, 150],
             yticks=[-150, -75, 0, 75, 150], xlabel="Reference change (min)", ylabel="Automated change (min)")
    left.set_aspect("equal", adjustable="box")
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, ms=4.5),
               Line2D([], [], marker="x", ls="", color=RUST, ms=5)]
    left.legend(handles, ["Same direction", "Opposite"], loc="lower center",
                bbox_to_anchor=(.56, 1.02), ncol=2, frameon=False, fontsize=8,
                columnspacing=.65, handletextpad=.1)
    selected = estimates[(estimates.cohort == "fixed_95pct") & (estimates.interval == "shared")]
    for key, name, color, mark, offset in [
        ("mae", "EEG estimate", BLUE, "o", -.13),
        ("no_change_mae", "Zero change", RUST, "s", .13),
    ]:
        vals = selected[selected.metric == key].sort_values("hours")
        right.errorbar(vals.hours+offset, vals.estimate,
                       yerr=np.vstack([vals.estimate-vals.low, vals.high-vals.estimate]),
                       color=color, ls="none", marker=mark, ms=5, mfc=color if mark == "o" else "white",
                       mew=1.05, lw=1.1, capsize=3, label=name, zorder=3)
    right.set(xlim=(3.35, 8.65), ylim=(0, 53), xticks=[4, 6, 8], yticks=[0, 10, 20, 30, 40, 50],
              xlabel="Hours after lights-off", ylabel="Mean absolute change error (min)")
    right.grid(axis="y", color="#DBE0E2", lw=.55)
    right.legend(loc="lower center", bbox_to_anchor=(.52, 1.02), ncol=2, fontsize=8,
                 frameon=False, columnspacing=.6, handletextpad=.12)
    panel(left, "a")
    panel(right, "b")
    return fig


def plot(result_dir, out):
    style()
    out.mkdir(parents=True, exist_ok=True)
    def primary(filename):
        frame = pd.read_csv(result_dir / filename)
        return frame.loc[frame.model == "SCA-FBTS"]
    save(recording_figure(primary("per_recording.csv")), out, 1)
    save(change_figure(primary("change_intervals.csv"), primary("change_estimates.csv")), out, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=ROOT / "results/scored_sleep_duration")
    parser.add_argument("--out", type=Path, default=ROOT / "paper/SleepAndBiologicalRhythms")
    args = parser.parse_args()
    plot(args.result_dir, args.out)
